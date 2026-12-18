import React, { useEffect, useState } from "react";
import { HorizontalBarChart, SimpleLineChart } from "./components/Charts";
import type {
  ChemStoreArtifact,
  EvalSummaryArtifact,
  GateArtifact,
  HistoryArtifact,
  MlopsArtifact,
  ReplayArtifact,
  RunReport,
  RunsArtifact,
} from "./types";

type TabId = "runs" | "evals" | "replay" | "search" | "mlops" | "trends";

interface DashboardBundle {
  runs: RunsArtifact;
  evals: EvalSummaryArtifact;
  replay: ReplayArtifact;
  chemstore: ChemStoreArtifact;
  mlops: MlopsArtifact;
  gate: GateArtifact;
  history: HistoryArtifact;
}

const DATA_BASE = `${import.meta.env.BASE_URL}data`;

async function fetchJson<T>(file: string): Promise<T> {
  const res = await fetch(`${DATA_BASE}/${file}`);
  if (!res.ok) {
    throw new Error(`Failed to load ${file}: HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<DashboardBundle | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<TabId>("runs");
  const [selectedRunId, setSelectedRunId] = useState<string>("");

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchJson<RunsArtifact>("runs.json"),
      fetchJson<EvalSummaryArtifact>("eval_summary.json"),
      fetchJson<ReplayArtifact>("replay.json"),
      fetchJson<ChemStoreArtifact>("chemstore.json"),
      fetchJson<MlopsArtifact>("mlops.json"),
      fetchJson<GateArtifact>("gate.json"),
      fetchJson<HistoryArtifact>("history.json"),
    ])
      .then(([runs, evals, replay, chemstore, mlops, gate, history]) => {
        if (!active) return;
        setBundle({ runs, evals, replay, chemstore, mlops, gate, history });
        if (runs.runs.length > 0) {
          setSelectedRunId(runs.runs[0].run_id);
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) {
    return (
      <div className="app-shell">
        <div className="panel">
          <h2>Failed to load static JSON artifacts</h2>
          <p className="mono">{error}</p>
          <p className="kpi-note">
            Generate fresh artifacts with <span className="mono">python scripts/export_dashboard_data.py</span>.
          </p>
        </div>
      </div>
    );
  }

  if (!bundle) {
    return (
      <div className="app-shell">
        <div className="panel">Loading chemistry-agents evaluation artifacts...</div>
      </div>
    );
  }

  const { runs, evals, replay, chemstore, mlops, gate, history } = bundle;
  const selectedRun: RunReport | undefined =
    runs.runs.find((r) => r.run_id === selectedRunId) ?? runs.runs[0];

  const gatePassedCount = gate.criteria.filter((c) => c.passed).length;
  const routingAcc = evals.routing ? evals.routing.accuracy : null;
  const ucbPool = replay.pool_replay["dmta_ucb_agent"]?.aggregate;
  const randPool = replay.pool_replay["baseline_random"]?.aggregate;
  const t2Sim = chemstore.tiers.T2?.similarity;

  return (
    <div className="app-shell">
      <header className="header">
        <div>
          <h1>chemistry-agents v2 — Evaluation &amp; Lifecycle Dashboard</h1>
          <p className="header-sub">
            Zero-backend static SPA reading repository JSON artifacts (Phases 4–8). No hard-coded metrics.
          </p>
        </div>
        <div>
          <span className={`badge ${gate.all_passed ? "badge-pass" : "badge-fail"}`}>
            Release Gate: {gatePassedCount}/{gate.criteria.length} {gate.all_passed ? "PASS" : "FAIL"}
          </span>
        </div>
      </header>

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Evaluated DMTA Runs</div>
          <div className="kpi-value">{runs.runs.length}</div>
          <div className="kpi-note">
            {evals.taxonomy.total_checks - evals.taxonomy.failed_checks}/{evals.taxonomy.total_checks} checks passed
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Routing Regression Accuracy</div>
          <div className="kpi-value">{routingAcc !== null ? pct(routingAcc) : "—"}</div>
          <div className="kpi-note">
            {evals.routing ? `${evals.routing.n_correct}/${evals.routing.n_queries} queries` : "N/A"}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">AKT1 Pool Active Hit Rate</div>
          <div className="kpi-value">{ucbPool ? pct(ucbPool.hit_rate.mean) : "—"}</div>
          <div className="kpi-note">
            {randPool ? `vs ${pct(randPool.hit_rate.mean)} random (${replay.seeds.length} seeds)` : ""}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">T2 (10⁷) Top-100 Similarity</div>
          <div className="kpi-value">
            {t2Sim?.c_extension ? `${t2Sim.c_extension.p50_ms.toFixed(1)} ms` : "—"}
          </div>
          <div className="kpi-note">
            {t2Sim?.speedup_vs_numpy ? `${t2Sim.speedup_vs_numpy.toFixed(1)}× vs NumPy` : ""}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Production Models</div>
          <div className="kpi-value">{mlops.models.filter((m) => m.stage === "production").length}</div>
          <div className="kpi-note">{mlops.models.map((m) => `${m.model_name}@${m.version}`).join(", ")}</div>
        </div>
      </section>

      <nav className="tabs" role="tablist">
        {(
          [
            ["runs", "DMTA Runs & Pareto"],
            ["evals", "Failure Taxonomy & Routing"],
            ["replay", "ChEMBL Replay & Ablation"],
            ["search", "ChemStore Benchmarks"],
            ["mlops", "Model Registry & Drift"],
            ["trends", "Release Gate & Trends"],
          ] as [TabId, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            role="tab"
            aria-selected={tab === id}
            className={`tab-btn ${tab === id ? "active" : ""}`}
            onClick={() => setTab(id)}
          >
            {label}
          </button>
        ))}
      </nav>

      {tab === "runs" && (
        <>
          <section className="panel">
            <h2>DMTA Campaign Run List</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Target</th>
                    <th className="num">Seed</th>
                    <th className="num">Cycles</th>
                    <th className="num">Front Size</th>
                    <th className="num">Route-Backed</th>
                    <th className="num">Oracle Calls</th>
                    <th className="num">Wall (s)</th>
                    <th className="num">Cost (USD)</th>
                    <th>Eval Status</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.runs.map((r) => (
                    <tr
                      key={r.run_id}
                      className={`clickable ${selectedRun?.run_id === r.run_id ? "selected" : ""}`}
                      onClick={() => setSelectedRunId(r.run_id)}
                    >
                      <td className="mono">{r.run_id}</td>
                      <td>{r.target_id}</td>
                      <td className="num">{r.seed}</td>
                      <td className="num">{r.cycles.length}</td>
                      <td className="num">{r.n_pareto_front}</td>
                      <td className="num">
                        {r.n_route_backed_front}/{r.n_pareto_front}
                      </td>
                      <td className="num">{Math.round(r.totals.n_oracle_calls ?? 0)}</td>
                      <td className="num">{(r.totals.wall_s ?? 0).toFixed(2)}</td>
                      <td className="num">${(r.totals.cost_usd ?? 0).toFixed(4)}</td>
                      <td>
                        <span className={`badge ${r.eval_passed ? "badge-pass" : "badge-fail"}`}>
                          {r.eval_passed ? "PASS" : `FAIL (${r.eval_n_failed})`}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {selectedRun && (
            <>
              <div className="grid-2">
                <section className="panel">
                  <h2>Pareto-Front Movement — {selectedRun.run_id}</h2>
                  <SimpleLineChart
                    title="Dominated Hypervolume by Cycle"
                    yLabel="HV"
                    color="#34d399"
                    points={selectedRun.cycles.map((c) => ({
                      xLabel: `C${c.cycle}`,
                      y: c.hypervolume,
                    }))}
                  />
                </section>
                <section className="panel">
                  <h2>Oracle Burn Timeline — {selectedRun.run_id}</h2>
                  <SimpleLineChart
                    title="Cumulative Oracle Calls"
                    yLabel="calls"
                    color="#38bdf8"
                    formatY={(v) => Math.round(v).toString()}
                    points={selectedRun.cycles.map((c) => ({
                      xLabel: `C${c.cycle}`,
                      y: c.oracle_calls_total,
                    }))}
                  />
                </section>
              </div>

              <section className="panel">
                <h2>Per-Cycle Timeline — {selectedRun.run_id}</h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th className="num">Cycle</th>
                        <th className="num">Proposed</th>
                        <th className="num">Scored</th>
                        <th className="num">Front Size</th>
                        <th className="num">Hypervolume</th>
                        <th className="num">HV Delta</th>
                        <th className="num">Mean Desirability</th>
                        <th className="num">Oracle Calls</th>
                        <th>Decision</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedRun.cycles.map((c) => (
                        <tr key={c.cycle}>
                          <td className="num">{c.cycle}</td>
                          <td className="num">{c.n_proposed}</td>
                          <td className="num">{c.n_scored}</td>
                          <td className="num">{c.front_size}</td>
                          <td className="num">{c.hypervolume.toFixed(4)}</td>
                          <td className="num">
                            {c.hypervolume_delta >= 0 ? "+" : ""}
                            {c.hypervolume_delta.toFixed(4)}
                          </td>
                          <td className="num">{c.mean_front_desirability.toFixed(4)}</td>
                          <td className="num">{c.oracle_calls_total}</td>
                          <td className="mono">{c.decision}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="panel">
                <h2>Top Final Pareto-Front Compounds ({selectedRun.pareto_front.length} total)</h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th className="num">#</th>
                        <th>SMILES</th>
                        <th className="num">Desirability</th>
                        <th>Synthesizability</th>
                        <th className="num">Cycle</th>
                        <th>Transform / Route</th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedRun.pareto_front.slice(0, 12).map((cmp, idx) => (
                        <tr key={cmp.smiles}>
                          <td className="num">{idx + 1}</td>
                          <td className="mono">{cmp.smiles}</td>
                          <td className="num">{cmp.aggregate_desirability.toFixed(4)}</td>
                          <td>
                            <span
                              className={`badge ${
                                cmp.synthesizability_kind === "route_backed"
                                  ? "badge-pass"
                                  : "badge-info"
                              }`}
                            >
                              {cmp.synthesizability_kind}
                            </span>
                          </td>
                          <td className="num">{cmp.cycle_introduced}</td>
                          <td className="mono">
                            {cmp.route ? `${cmp.route.reaction_name} (depth ${cmp.route.depth})` : cmp.transform_name}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}
        </>
      )}

      {tab === "evals" && (
        <div className="grid-2">
          <section className="panel">
            <h2>Failure Taxonomy Breakdown (10 Categories)</h2>
            <p className="kpi-note">
              Evaluated {evals.n_runs} runs ({evals.taxonomy.total_checks} checks total, {evals.taxonomy.failed_checks} failed).
            </p>
            <div className="table-wrap" style={{ marginTop: 12 }}>
              <table>
                <thead>
                  <tr>
                    <th>Category</th>
                    <th className="num">Failures</th>
                    <th className="num">Runs Affected</th>
                    <th className="num">Run Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(evals.taxonomy.categories).map(([cat, info]) => (
                    <tr key={cat}>
                      <td className="mono">{cat}</td>
                      <td className="num">{info.count}</td>
                      <td className="num">{info.runs_affected}</td>
                      <td className="num">
                        <span className={`badge ${info.count === 0 ? "badge-pass" : "badge-fail"}`}>
                          {pct(info.run_rate)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {evals.routing && (
            <section className="panel">
              <h2>Specialist Routing Confusion Matrix</h2>
              <p className="kpi-note">
                Dataset: <span className="mono">{evals.routing.dataset}</span> — Accuracy:{" "}
                <strong>
                  {pct(evals.routing.accuracy, 2)} ({evals.routing.n_correct}/{evals.routing.n_queries})
                </strong>
              </p>

              <h3>Expected (rows) × Predicted (columns)</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Expected \ Pred</th>
                      {Object.keys(evals.routing.confusion_matrix).map((cls) => (
                        <th key={cls} className="cm-cell">
                          {cls}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(evals.routing.confusion_matrix).map(([expCls, row]) => (
                      <tr key={expCls}>
                        <td className="mono">{expCls}</td>
                        {Object.keys(evals.routing!.confusion_matrix).map((predCls) => {
                          const val = row[predCls] ?? 0;
                          const isDiag = expCls === predCls;
                          const bg =
                            val === 0
                              ? "transparent"
                              : isDiag
                              ? "rgba(52, 211, 153, 0.25)"
                              : "rgba(248, 113, 113, 0.30)";
                          return (
                            <td key={predCls} className="cm-cell" style={{ background: bg }}>
                              {val}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h3>Per-Class Precision / Recall / F1</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th className="num">Support</th>
                      <th className="num">Precision</th>
                      <th className="num">Recall</th>
                      <th className="num">F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(evals.routing.per_class).map(([cls, m]) => (
                      <tr key={cls}>
                        <td className="mono">{cls}</td>
                        <td className="num">{m.support}</td>
                        <td className="num">{m.precision.toFixed(3)}</td>
                        <td className="num">{m.recall.toFixed(3)}</td>
                        <td className="num">{m.f1.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}

      {tab === "replay" && (
        <>
          <section className="panel">
            <h2>
              Retrospective Campaign Replay — {replay.provenance.target_chembl_id} ({replay.provenance.chembl_release})
            </h2>
            <p className="kpi-note">
              {replay.provenance.n_unique_compounds.toLocaleString()} standardized compounds ({replay.provenance.year_min}–
              {replay.provenance.year_max}), split year <strong>{replay.split_summary.split_year}</strong> (Prior:{" "}
              {replay.split_summary.n_prior} / Future: {replay.split_summary.n_future}, future base active rate{" "}
              {pct(replay.split_summary.future_active_rate)}), {replay.seeds.length} seeds.
            </p>

            <h3>1. Pool-Based Active-Learning DMTA Replay (100 selected / {replay.split_summary.n_future} future)</h3>
            <HorizontalBarChart
              maxValue={1.0}
              items={Object.entries(replay.pool_replay).map(([method, data]) => ({
                label: method,
                value: data.aggregate.hit_rate.mean,
                std: data.aggregate.hit_rate.std,
                color: method === "baseline_random" ? "#94a3b8" : method === "dmta_ucb_agent" ? "#34d399" : "#38bdf8",
                display: `${pct(data.aggregate.hit_rate.mean)} ± ${pct(data.aggregate.hit_rate.std)}`,
              }))}
            />

            <div className="table-wrap" style={{ marginTop: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th className="num">Hit Rate</th>
                    <th className="num">Active Recall</th>
                    <th className="num">Enrichment Factor</th>
                    <th className="num">Mean pChEMBL</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(replay.pool_replay).map(([method, data]) => {
                    const a = data.aggregate;
                    return (
                      <tr key={method}>
                        <td className="mono">{method}</td>
                        <td className="num">
                          {pct(a.hit_rate.mean)} ± {pct(a.hit_rate.std)}
                        </td>
                        <td className="num">
                          {pct(a.active_recall.mean, 2)} ± {pct(a.active_recall.std, 2)}
                        </td>
                        <td className="num">
                          {a.enrichment_factor.mean.toFixed(3)}× ± {a.enrichment_factor.std.toFixed(3)}
                        </td>
                        <td className="num">
                          {a.mean_pchembl.mean.toFixed(3)} ± {a.mean_pchembl.std.toFixed(3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <h2>
              2. De Novo Analog Replay &amp; Mined-Transform Ablation ({replay.n_mined_mmps_total.toLocaleString()} prior
              MMPs → {replay.n_exported_design_rules} rules)
            </h2>
            <HorizontalBarChart
              maxValue={0.6}
              items={Object.entries(replay.denovo_replay).map(([method, data]) => ({
                label: method,
                value: data.aggregate.mean_max_tc_to_future_active.mean,
                std: data.aggregate.mean_max_tc_to_future_active.std,
                color: method.includes("with_mined") ? "#a78bfa" : "#38bdf8",
              }))}
            />
            <div className="table-wrap" style={{ marginTop: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th className="num">Exact Rediscovery</th>
                    <th className="num">Scaffold Rediscovery</th>
                    <th className="num">NN Active (Tc ≥ 0.70)</th>
                    <th className="num">Mean Max-Tc</th>
                    <th className="num">Novel &amp; Plausible</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(replay.denovo_replay).map(([method, data]) => {
                    const a = data.aggregate;
                    return (
                      <tr key={method}>
                        <td className="mono">{method}</td>
                        <td className="num">{pct(a.exact_rediscovery_rate.mean, 2)}</td>
                        <td className="num">{pct(a.scaffold_rediscovery_rate.mean, 2)}</td>
                        <td className="num">{pct(a.nn_active_tc70_rate.mean, 2)}</td>
                        <td className="num">
                          {a.mean_max_tc_to_future_active.mean.toFixed(4)} ±{" "}
                          {a.mean_max_tc_to_future_active.std.toFixed(4)}
                        </td>
                        <td className="num">{a.novel_and_plausible_count.mean.toFixed(1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="callout">
              <strong>Honest ablation result:</strong> Adding 30 prior-only single-cut MMP rules moved de novo mean
              max-Tc by{" "}
              <span className="mono">
                {(
                  (replay.denovo_replay["dmta_with_mined_mmp"]?.aggregate.mean_max_tc_to_future_active.mean ?? 0) -
                  (replay.denovo_replay["dmta_without_mined_mmp"]?.aggregate.mean_max_tc_to_future_active.mean ?? 0)
                ).toFixed(4)}
              </span>{" "}
              (within seed noise). No biological efficacy claim is made for novel proposals.
            </div>
          </section>
        </>
      )}

      {tab === "search" && (
        <>
          <section className="panel">
            <h2>Chemical Search Benchmarks by Tier (Packed 2048-bit Morgan FP)</h2>
            <p className="kpi-note">
              Hardware: <span className="mono">{chemstore.hardware.platform}</span> ({chemstore.hardware.cpu_count}{" "}
              threads, Python {chemstore.hardware.python}, AVX2={String(chemstore.hardware.avx2_enabled)}).
            </p>
            <div className="table-wrap" style={{ marginTop: 12 }}>
              <table>
                <thead>
                  <tr>
                    <th>Tier</th>
                    <th className="num">Compounds</th>
                    <th className="num">Store Size</th>
                    <th>Scope</th>
                    <th className="num">C/AVX2 p50</th>
                    <th className="num">C/AVX2 p95</th>
                    <th className="num">NumPy Ref</th>
                    <th className="num">Speedup</th>
                  </tr>
                </thead>
                <tbody>
                  {chemstore.tiers.T0 && (
                    <tr>
                      <td>
                        <strong>T0</strong>
                      </td>
                      <td className="num">{chemstore.tiers.T0.n_compounds.toLocaleString()}</td>
                      <td className="num">{chemstore.tiers.T0.fp_size_mb.toFixed(2)} MB</td>
                      <td className="mono">{chemstore.tiers.T0.kind}</td>
                      <td className="num">{chemstore.tiers.T0.similarity.c_extension?.p50_ms.toFixed(3)} ms</td>
                      <td className="num">{chemstore.tiers.T0.similarity.c_extension?.p95_ms.toFixed(3)} ms</td>
                      <td className="num">{chemstore.tiers.T0.similarity.numpy_fallback?.p50_ms.toFixed(2)} ms</td>
                      <td className="num">
                        <strong>{chemstore.tiers.T0.similarity.speedup_vs_numpy?.toFixed(1)}×</strong>
                      </td>
                    </tr>
                  )}
                  {chemstore.tiers.T1 && (
                    <tr>
                      <td>
                        <strong>T1</strong>
                      </td>
                      <td className="num">{chemstore.tiers.T1.n_compounds_fp.toLocaleString()}</td>
                      <td className="num">{chemstore.tiers.T1.fp_size_mb.toFixed(1)} MB</td>
                      <td className="mono">{chemstore.tiers.T1.kind}</td>
                      <td className="num">{chemstore.tiers.T1.similarity.c_extension?.p50_ms.toFixed(2)} ms</td>
                      <td className="num">{chemstore.tiers.T1.similarity.c_extension?.p95_ms.toFixed(2)} ms</td>
                      <td className="num">{chemstore.tiers.T1.similarity.numpy_fallback?.p50_ms.toFixed(1)} ms</td>
                      <td className="num">
                        <strong>{chemstore.tiers.T1.similarity.speedup_vs_numpy?.toFixed(1)}×</strong>
                      </td>
                    </tr>
                  )}
                  {chemstore.tiers.T2 && (
                    <tr>
                      <td>
                        <strong>T2</strong>
                      </td>
                      <td className="num">{chemstore.tiers.T2.n_compounds_fp.toLocaleString()}</td>
                      <td className="num">{chemstore.tiers.T2.fp_size_gb.toFixed(2)} GiB</td>
                      <td className="mono">{chemstore.tiers.T2.kind}</td>
                      <td className="num">{chemstore.tiers.T2.similarity.c_extension?.p50_ms.toFixed(1)} ms</td>
                      <td className="num">{chemstore.tiers.T2.similarity.c_extension?.p95_ms.toFixed(1)} ms</td>
                      <td className="num">{chemstore.tiers.T2.similarity.numpy_single_query_ms?.toFixed(1)} ms</td>
                      <td className="num">
                        <strong>{chemstore.tiers.T2.similarity.speedup_vs_numpy?.toFixed(1)}×</strong>
                      </td>
                    </tr>
                  )}
                  {chemstore.tiers.T3 && (
                    <tr>
                      <td>
                        <strong>T3</strong>
                      </td>
                      <td className="num">{chemstore.tiers.T3.n_compounds_fp.toLocaleString()}</td>
                      <td className="num">{chemstore.tiers.T3.fp_size_gb.toFixed(2)} GiB</td>
                      <td className="mono">{chemstore.tiers.T3.kind}</td>
                      <td className="num">{chemstore.tiers.T3.similarity.c_extension?.p50_ms.toFixed(1)} ms</td>
                      <td className="num">{chemstore.tiers.T3.similarity.c_extension?.p95_ms.toFixed(1)} ms</td>
                      <td className="num">—</td>
                      <td className="num">—</td>
                    </tr>
                  )}
                  <tr>
                    <td>
                      <strong>T4</strong>
                    </td>
                    <td className="num">10⁹+</td>
                    <td className="num">238+ GiB</td>
                    <td className="mono">sharded cloud/HPC (unrun design only)</td>
                    <td className="num">—</td>
                    <td className="num">—</td>
                    <td className="num">—</td>
                    <td className="num">—</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid-2">
            {chemstore.tiers.T0?.substructure && (
              <section className="panel">
                <h2>T0 Substructure Prescreen Selectivity</h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Motif</th>
                        <th>SMARTS</th>
                        <th className="num">Matches</th>
                        <th className="num">Selectivity</th>
                        <th className="num">Latency</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(chemstore.tiers.T0.substructure.queries).map(([name, q]) => (
                        <tr key={name}>
                          <td>{name}</td>
                          <td className="mono">{q.smarts}</td>
                          <td className="num">{q.n_matches_total.toLocaleString()}</td>
                          <td className="num">{pct(q.prescreen_selectivity, 2)}</td>
                          <td className="num">{q.latency_ms.toFixed(2)} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            <section className="panel">
              <h2>HNSW Embedding Search (k = 100)</h2>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Tier</th>
                      <th className="num">Vectors</th>
                      <th className="num">Build (s)</th>
                      <th className="num">p50 (ms)</th>
                      <th className="num">Recall@100</th>
                    </tr>
                  </thead>
                  <tbody>
                    {chemstore.tiers.T0?.embedding_hnsw && (
                      <tr>
                        <td>T0 (real mols)</td>
                        <td className="num">{chemstore.tiers.T0.n_compounds.toLocaleString()}</td>
                        <td className="num">{chemstore.tiers.T0.embedding_hnsw.build_s.toFixed(2)}</td>
                        <td className="num">{chemstore.tiers.T0.embedding_hnsw.latency.p50_ms.toFixed(3)}</td>
                        <td className="num">
                          <strong>{chemstore.tiers.T0.embedding_hnsw.recall_at_100.toFixed(4)}</strong>
                        </td>
                      </tr>
                    )}
                    {chemstore.tiers.T1?.embedding_hnsw_100k && (
                      <tr>
                        <td>T1 subset (Gaussian)</td>
                        <td className="num">{chemstore.tiers.T1.embedding_hnsw_100k.n_vectors.toLocaleString()}</td>
                        <td className="num">{chemstore.tiers.T1.embedding_hnsw_100k.build_s.toFixed(2)}</td>
                        <td className="num">{chemstore.tiers.T1.embedding_hnsw_100k.latency.p50_ms.toFixed(3)}</td>
                        <td className="num">
                          <strong>{chemstore.tiers.T1.embedding_hnsw_100k.recall_at_100.toFixed(4)}</strong>
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}

      {tab === "mlops" && (
        <div className="grid-2">
          {mlops.models.map((m) => (
            <section key={`${m.model_name}@${m.version}`} className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <h2 style={{ margin: 0 }}>
                  {m.model_name}@{m.version}
                </h2>
                <span className="badge badge-pass">{m.stage}</span>
              </div>
              <p className="kpi-note mono" style={{ marginTop: 6 }}>
                {m.data_version} | split: {m.split_method} ({m.n_train}/{m.n_val}/{m.n_test})
              </p>

              <h3>Held-Out Bemis–Murcko Scaffold Metrics (95% Bootstrap CI)</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th className="num">Point Estimate</th>
                      <th className="num">95% CI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(m.metrics).map(([k, val]) => {
                      const ci = m.metric_cis[k];
                      return (
                        <tr key={k}>
                          <td className="mono">{k}</td>
                          <td className="num">{val.toFixed(4)}</td>
                          <td className="num mono">
                            {ci ? `[${ci[0].toFixed(4)}, ${ci[1].toFixed(4)}]` : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <h3>Drift &amp; Applicability Domain Monitor</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Probe Batch</th>
                      <th className="num">Pred PSI</th>
                      <th className="num">Novel Scaffolds</th>
                      <th className="num">OOD Rate</th>
                      <th>Alert</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        ["In-Distribution", m.monitoring.in_distribution],
                        ["Shifted Probe", m.monitoring.shifted_probe],
                      ] as const
                    ).map(([label, dr]) => (
                      <tr key={label}>
                        <td>{label}</td>
                        <td className="num">{dr.prediction_psi.toFixed(3)}</td>
                        <td className="num">{pct(dr.novel_scaffold_rate)}</td>
                        <td className="num">{pct(dr.out_of_domain_rate)}</td>
                        <td>
                          <span className={`badge ${dr.alert_triggered ? "badge-warn" : "badge-pass"}`}>
                            {dr.alert_triggered ? `ALERT (${dr.alerts.length})` : "OK"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ))}
        </div>
      )}

      {tab === "trends" && (
        <>
          <section className="panel">
            <h2>CI Release Criteria Gate ({gate.criteria_path})</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Criterion</th>
                    <th>Status</th>
                    <th className="num">Measured</th>
                    <th className="num">Threshold</th>
                    <th>Details</th>
                  </tr>
                </thead>
                <tbody>
                  {gate.criteria.map((c) => (
                    <tr key={c.name}>
                      <td className="mono">{c.name}</td>
                      <td>
                        <span className={`badge ${c.passed ? "badge-pass" : "badge-fail"}`}>
                          {c.passed ? "PASS" : "FAIL"}
                        </span>
                      </td>
                      <td className="num mono">{String(c.measured)}</td>
                      <td className="num mono">{String(c.threshold)}</td>
                      <td>{c.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid-2">
            <section className="panel">
              <h2>Nightly Gate Pass Ratio Trend</h2>
              <SimpleLineChart
                title="Criteria Passed (%)"
                yLabel="%"
                color="#34d399"
                formatY={(v) => `${v.toFixed(0)}%`}
                points={history.snapshots.map((s) => ({
                  xLabel: s.date,
                  y: s.total_criteria > 0 ? (s.passed_criteria / s.total_criteria) * 100 : 0,
                }))}
              />
            </section>
            <section className="panel">
              <h2>T0 Similarity p95 Latency Trend</h2>
              <SimpleLineChart
                title="ChemStore T0 p95"
                yLabel="ms"
                color="#a78bfa"
                formatY={(v) => `${v.toFixed(2)}`}
                points={history.snapshots.map((s) => ({
                  xLabel: s.date,
                  y: s.chemstore_t0_p95_ms ?? 0,
                }))}
              />
            </section>
          </div>
        </>
      )}

      <footer className="footer">
        <span>Artifacts exported: {runs.generated_at}</span>
        <span>Reproduce: python scripts/export_dashboard_data.py --out dashboard/public/data</span>
      </footer>
    </div>
  );
};

export default App;
