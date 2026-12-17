/*
 * Zero-copy C Tanimoto top-k kernel over packed 2048-bit (32 x uint64_t) fingerprints.
 *
 * Reads directly from any Python buffer (in-RAM NumPy ndarray or disk-backed np.memmap)
 * with O(k) working memory via a binary min-heap and releases the GIL during scans.
 * Uses __builtin_popcountll with an optional AVX2 SIMD path when compiled with -mavx2
 * or CHEMISTRY_AGENTS_NATIVE=1.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define FP_WORDS 32
#define FP_BYTES 256

static inline uint32_t popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

#if defined(__AVX2__)
/* Fast 256-bit byte-nibble lookup popcount (Mula et al., 2018) */
static inline __m256i popcnt256_epi8(__m256i v) {
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    __m256i lo = _mm256_and_si256(v, low_mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    __m256i cnt_lo = _mm256_shuffle_epi8(lookup, lo);
    __m256i cnt_hi = _mm256_shuffle_epi8(lookup, hi);
    return _mm256_sad_epu8(_mm256_add_epi8(cnt_lo, cnt_hi), _mm256_setzero_si256());
}

static inline uint32_t hsum256_epi64(__m256i acc) {
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, acc);
    return (uint32_t)(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
}

static inline double tanimoto_row_avx2(const uint64_t *q, const uint64_t *r, uint32_t q_pop) {
    __m256i acc_inter = _mm256_setzero_si256();
    __m256i acc_rpop = _mm256_setzero_si256();
    for (int i = 0; i < FP_WORDS; i += 4) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        acc_inter = _mm256_add_epi64(acc_inter, popcnt256_epi8(_mm256_and_si256(vq, vr)));
        acc_rpop = _mm256_add_epi64(acc_rpop, popcnt256_epi8(vr));
    }
    uint32_t inter = hsum256_epi64(acc_inter);
    uint32_t r_pop = hsum256_epi64(acc_rpop);
    uint32_t uni = q_pop + r_pop - inter;
    return uni == 0 ? 0.0 : (double)inter / (double)uni;
}
#endif

static inline double tanimoto_row_scalar(const uint64_t *q, const uint64_t *r, uint32_t q_pop) {
    uint32_t inter = 0;
    uint32_t r_pop = 0;
    for (int w = 0; w < FP_WORDS; ++w) {
        uint64_t rw = r[w];
        inter += popcnt64(q[w] & rw);
        r_pop += popcnt64(rw);
    }
    uint32_t uni = q_pop + r_pop - inter;
    return uni == 0 ? 0.0 : (double)inter / (double)uni;
}

static inline double tanimoto_row(const uint64_t *q, const uint64_t *r, uint32_t q_pop) {
#if defined(__AVX2__)
    return tanimoto_row_avx2(q, r, q_pop);
#else
    return tanimoto_row_scalar(q, r, q_pop);
#endif
}

typedef struct {
    int64_t idx;
    double score;
} Hit;

/* Min-heap comparator: smaller score (or larger index on tie) is at root */
static inline int hit_worse(Hit a, Hit b) {
    if (a.score != b.score) return a.score < b.score;
    return a.idx > b.idx;
}

static void heap_sift_down(Hit *heap, Py_ssize_t n, Py_ssize_t i) {
    while (1) {
        Py_ssize_t left = 2 * i + 1;
        Py_ssize_t right = left + 1;
        Py_ssize_t smallest = i;
        if (left < n && hit_worse(heap[left], heap[smallest])) smallest = left;
        if (right < n && hit_worse(heap[right], heap[smallest])) smallest = right;
        if (smallest == i) break;
        Hit tmp = heap[i];
        heap[i] = heap[smallest];
        heap[smallest] = tmp;
        i = smallest;
    }
}

static void heap_sift_up(Hit *heap, Py_ssize_t i) {
    while (i > 0) {
        Py_ssize_t parent = (i - 1) / 2;
        if (!hit_worse(heap[i], heap[parent])) break;
        Hit tmp = heap[i];
        heap[i] = heap[parent];
        heap[parent] = tmp;
        i = parent;
    }
}

static int cmp_hit_desc(const void *pa, const void *pb) {
    const Hit *a = (const Hit *)pa;
    const Hit *b = (const Hit *)pb;
    if (a->score < b->score) return 1;
    if (a->score > b->score) return -1;
    if (a->idx < b->idx) return -1;
    if (a->idx > b->idx) return 1;
    return 0;
}

static PyObject *py_topk(PyObject *self, PyObject *args) {
    Py_buffer q_buf, s_buf;
    Py_ssize_t n_rows = 0;
    Py_ssize_t k = 10;
    double threshold = 0.0;

    if (!PyArg_ParseTuple(args, "y*y*nnd", &q_buf, &s_buf, &n_rows, &k, &threshold)) {
        return NULL;
    }
    if (q_buf.len != FP_BYTES) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        PyErr_Format(PyExc_ValueError, "query_fp must be %d bytes, got %zd", FP_BYTES, q_buf.len);
        return NULL;
    }
    if (n_rows < 0 || s_buf.len < n_rows * (Py_ssize_t)FP_BYTES) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        PyErr_SetString(PyExc_ValueError, "store buffer is smaller than n_rows * 256 bytes");
        return NULL;
    }
    if (k <= 0 || n_rows == 0) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        return Py_BuildValue("([],[])");
    }

    Py_ssize_t cap = k < n_rows ? k : n_rows;
    Hit *heap = (Hit *)malloc((size_t)cap * sizeof(Hit));
    if (!heap) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        return PyErr_NoMemory();
    }

    const uint64_t *q_ptr = (const uint64_t *)q_buf.buf;
    const uint64_t *s_ptr = (const uint64_t *)s_buf.buf;

    uint32_t q_pop = 0;
    for (int w = 0; w < FP_WORDS; ++w) {
        q_pop += popcnt64(q_ptr[w]);
    }

    Py_ssize_t heap_size = 0;

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n_rows; ++i) {
        double score = tanimoto_row(q_ptr, s_ptr + i * FP_WORDS, q_pop);
        if (score < threshold) continue;
        Hit h = {(int64_t)i, score};
        if (heap_size < cap) {
            heap[heap_size] = h;
            heap_sift_up(heap, heap_size);
            heap_size++;
        } else if (hit_worse(heap[0], h)) {
            heap[0] = h;
            heap_sift_down(heap, heap_size, 0);
        }
    }
    if (heap_size > 1) {
        qsort(heap, (size_t)heap_size, sizeof(Hit), cmp_hit_desc);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&s_buf);

    PyObject *idx_list = PyList_New(heap_size);
    PyObject *score_list = PyList_New(heap_size);
    if (!idx_list || !score_list) {
        Py_XDECREF(idx_list);
        Py_XDECREF(score_list);
        free(heap);
        return NULL;
    }

    for (Py_ssize_t i = 0; i < heap_size; ++i) {
        PyList_SET_ITEM(idx_list, i, PyLong_FromLongLong(heap[i].idx));
        PyList_SET_ITEM(score_list, i, PyFloat_FromDouble(heap[i].score));
    }
    free(heap);
    return Py_BuildValue("(NN)", idx_list, score_list);
}

static PyObject *py_similarity_batch(PyObject *self, PyObject *args) {
    Py_buffer q_buf, s_buf;
    Py_ssize_t n_rows = 0;

    if (!PyArg_ParseTuple(args, "y*y*n", &q_buf, &s_buf, &n_rows)) {
        return NULL;
    }
    if (q_buf.len != FP_BYTES || n_rows < 0 || s_buf.len < n_rows * (Py_ssize_t)FP_BYTES) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer size for similarity_batch");
        return NULL;
    }

    double *scores = (double *)malloc((size_t)(n_rows > 0 ? n_rows : 1) * sizeof(double));
    if (!scores) {
        PyBuffer_Release(&q_buf);
        PyBuffer_Release(&s_buf);
        return PyErr_NoMemory();
    }

    const uint64_t *q_ptr = (const uint64_t *)q_buf.buf;
    const uint64_t *s_ptr = (const uint64_t *)s_buf.buf;
    uint32_t q_pop = 0;
    for (int w = 0; w < FP_WORDS; ++w) {
        q_pop += popcnt64(q_ptr[w]);
    }

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n_rows; ++i) {
        scores[i] = tanimoto_row(q_ptr, s_ptr + i * FP_WORDS, q_pop);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&s_buf);

    PyObject *out = PyList_New(n_rows);
    if (!out) {
        free(scores);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < n_rows; ++i) {
        PyList_SET_ITEM(out, i, PyFloat_FromDouble(scores[i]));
    }
    free(scores);
    return out;
}

static PyObject *py_has_avx2(PyObject *self, PyObject *Py_UNUSED(ignored)) {
#if defined(__AVX2__)
    Py_RETURN_TRUE;
#else
    Py_RETURN_FALSE;
#endif
}

static PyMethodDef TanimotoMethods[] = {
    {"topk", py_topk, METH_VARARGS, "Exact top-k Tanimoto similarity over packed 2048-bit fingerprints."},
    {"similarity_batch", py_similarity_batch, METH_VARARGS, "Exact Tanimoto similarity against all rows."},
    {"has_avx2", py_has_avx2, METH_NOARGS, "Return True if compiled with AVX2 popcount path."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef tanimoto_module = {
    PyModuleDef_HEAD_INIT,
    "_tanimoto",
    "Fast C Tanimoto similarity kernel over packed 2048-bit fingerprints.",
    -1,
    TanimotoMethods
};

PyMODINIT_FUNC PyInit__tanimoto(void) {
    return PyModule_Create(&tanimoto_module);
}
