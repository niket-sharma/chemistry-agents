# Trajectory Schema (`SCHEMA_VERSION = "1.0"`)

Every instrumented run writes an append-only directory under `runs/<run_id>/`:

```text
runs/<run_id>/
  manifest.json      # RunManifest metadata and running totals (updated atomically)
  trajectory.jsonl   # One serialized Step JSON object per line (flushed per step)
```

## Dataclasses (`src/chemistry_agents/telemetry/schema.py`)

### `RunManifest` (`manifest.json`)

| Field | Type | Description |
|---|---|---|
| `run_id` | `str` | Unique identifier for the run (`YYYYMMDDTHHMMSSZ_<hex>` by default). |
| `schema_version` | `str` | Trajectory schema version (`"1.0"`). |
| `git_sha` | `str` | Short git SHA of the checkout at run start (`"unknown"` if unavailable). |
| `seed` | `int` | Explicit deterministic seed recorded for reproducibility. |
| `config` | `dict[str, Any]` | Serialized run configuration. |
| `model_identifiers` | `dict[str, str]` | Model names/checkpoints/registry versions used in the run. |
| `data_versions` | `dict[str, str]` | Dataset or index version identifiers/checksums. |
| `started_at` | `str` | UTC ISO-8601 timestamp when `start_run()` was called. |
| `finished_at` | `str \| null` | UTC ISO-8601 timestamp when `finish_run()` completed (`null` for crashed/partial runs). |
| `totals` | `dict[str, float]` | Exact aggregates: `cost_usd`, `tokens`, `wall_s`, `n_tool_calls`, `n_oracle_calls`. |

### `Step` (one line in `trajectory.jsonl`)

| Field | Type | Description |
|---|---|---|
| `step_index` | `int` | Zero-based monotonically increasing step index. |
| `kind` | `str` | One of `plan`, `design`, `predict`, `simulate`, `analyze`, `decide`, `review`, `search`. |
| `inputs` | `dict[str, Any]` | Bounded JSON-safe inputs passed to the step. |
| `outputs` | `dict[str, Any]` | Bounded JSON-safe outputs (includes `"error"` if an exception interrupted the step). |
| `tool_calls` | `list[ToolCall]` | All tool/predictor/LLM calls executed within this step. |
| `reasoning` | `str \| null` | Verbatim reasoning text if emitted. |
| `timestamp` | `str` | UTC ISO-8601 timestamp when the step began. |

### `ToolCall`

| Field | Type | Description |
|---|---|---|
| `call_id` | `str` | Run-unique monotonic call ID (`call_000001`, ...). |
| `tool_name` | `str` | Qualified callable name (e.g. `SolubilityAgent.predict_single`, `PubChemTool.search_compound`). |
| `arguments` | `dict[str, Any]` | Actual passed arguments; SMILES arguments are annotated with `canonical_smiles` / `canonical_smiles_list` via `telemetry.chem.canonical`. |
| `returned` | `Any` | Bounded JSON-safe return value (truncated if large). |
| `ok` | `bool` | `true` if the call returned normally, `false` if it raised an exception. |
| `error` | `str \| null` | `"<ExceptionType>: <message>"` when `ok` is `false`. |
| `duration_ms` | `float` | Wall-clock duration in milliseconds. |
| `cost_usd` | `float` | Monetary API cost (default `0.0`). |
| `tokens_in` | `int` | Prompt/input token count (default `0`). |
| `tokens_out` | `int` | Completion/output token count (default `0`). |

## Crash Resilience & Budget Honesty

- Each `Step` is flushed to `trajectory.jsonl` immediately on `with recorder.step(...):` exit, including on exceptions.
- `manifest.json` is atomically rewritten (`manifest.json.tmp` → `manifest.json`) after every step and tool call, so partial runs always leave a parseable manifest with `finished_at: null`.
- `manifest.totals["n_tool_calls"]`, `cost_usd`, and `tokens` are incremented exclusively from recorded `ToolCall` records, guaranteeing exact agreement with `trajectory.jsonl`.

## Instrumentation API (`src/chemistry_agents/telemetry/instrument.py`)

- `wrap_agent(obj, recorder, recursive=True)`: non-invasively wraps `BaseChemistryAgent.predict_*`, `PubChemTool`, `LAMMPSTool`, `SimulationAICoupler`, and composed sub-agents/tools in place without modifying any files under `agents/` or `tools/`.
- `@traced_tool(...)`: decorator for standalone functions/tools; automatically binds to the active `TrajectoryRecorder` via `ContextVar` when running and acts as a zero-overhead pass-through otherwise.
