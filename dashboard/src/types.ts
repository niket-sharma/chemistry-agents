export interface CycleSummary {
  cycle: number;
  n_proposed: number;
  n_scored: number;
  front_size: number;
  hypervolume: number;
  hypervolume_delta: number;
  mean_front_desirability: number;
  oracle_calls_total: number;
  decision: string;
  sar_summary?: Record<string, { count: number; mean_deltas: Record<string, number> }>;
}

export interface ProvenanceStep {
  cycle: number;
  smiles: string;
  transform: string;
}

export interface SynthesisRoute {
  reaction_name: string;
  reaction_smarts: string;
  reactants: string[];
  building_block_ids?: string[];
  depth: number;
}

export interface CompoundRecord {
  smiles: string;
  aggregate_desirability: number;
  synthesizability_kind: string;
  cycle_introduced: number;
  transform_name: string;
  properties?: Record<string, number>;
  route?: SynthesisRoute | null;
  provenance_chain: ProvenanceStep[];
}

export interface RunReport {
  run_id: string;
  target_id: string;
  stop_reason: string;
  seed: number;
  config_hash: string;
  config_path?: string;
  totals: {
    cost_usd?: number;
    wall_s?: number;
    n_tool_calls?: number;
    n_oracle_calls?: number;
    tokens?: number;
  };
  n_total_compounds: number;
  n_pareto_front: number;
  n_route_backed_front: number;
  cycles: CycleSummary[];
  pareto_front: CompoundRecord[];
  eval_passed: boolean;
  eval_n_checks: number;
  eval_n_failed: number;
}

export interface RunsArtifact {
  generated_at: string;
  runs: RunReport[];
}

export interface TaxonomyCategory {
  count: number;
  runs_affected: number;
  run_rate: number;
}

export interface RoutingClassMetrics {
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface RoutingReport {
  dataset: string;
  n_queries: number;
  n_correct: number;
  accuracy: number;
  labels?: string[];
  confusion_matrix: Record<string, Record<string, number>>;
  per_class: Record<string, RoutingClassMetrics>;
}

export interface EvalSummaryArtifact {
  evaluated_at: string;
  n_runs: number;
  all_passed: boolean;
  taxonomy: {
    total_checks: number;
    failed_checks: number;
    categories: Record<string, TaxonomyCategory>;
  };
  routing: RoutingReport | null;
}

export interface StatPair {
  mean: number;
  std: number;
}

export interface ReplayArtifact {
  provenance: {
    chembl_release: string;
    chembl_release_date: string;
    access_date: string;
    licence: string;
    target_chembl_id: string;
    n_raw_records: number;
    n_unique_compounds: number;
    sha256: string;
    year_min: number;
    year_max: number;
  };
  split_summary: {
    split_year: number;
    n_prior: number;
    n_prior_actives: number;
    prior_active_rate: number;
    n_future: number;
    n_future_actives: number;
    future_active_rate: number;
    prior_years: [number, number];
    future_years: [number, number];
    active_threshold_pchembl: number;
  };
  seeds: number[];
  n_mined_mmps_total: number;
  n_exported_design_rules: number;
  pool_replay: Record<string, { aggregate: Record<string, StatPair> }>;
  denovo_replay: Record<string, { aggregate: Record<string, StatPair> }>;
}

export interface LatencyStats {
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
}

export interface ChemStoreArtifact {
  hardware: {
    platform: string;
    processor: string;
    cpu_count: number;
    python: string;
    c_extension_available: boolean;
    avx2_enabled: boolean;
  };
  tiers: {
    T0?: {
      kind: string;
      n_compounds: number;
      ingest_throughput_mol_s: number;
      ingest_wall_s: number;
      fp_build_s: number;
      fp_size_mb: number;
      similarity: {
        c_extension?: LatencyStats;
        numpy_fallback?: LatencyStats;
        speedup_vs_numpy?: number;
        k: number;
        n_rows: number;
      };
      substructure?: {
        build_s: number;
        index_size_mb: number;
        queries: Record<
          string,
          {
            smarts: string;
            n_matches_total: number;
            n_prescreen_survivors: number;
            prescreen_selectivity: number;
            latency_ms: number;
          }
        >;
      };
      embedding_hnsw?: {
        dim: number;
        build_s: number;
        recall_at_100: number;
        latency: LatencyStats;
      };
    };
    T1?: {
      kind: string;
      n_compounds_fp: number;
      fp_size_mb: number;
      similarity: {
        c_extension?: LatencyStats;
        numpy_fallback?: LatencyStats;
        speedup_vs_numpy?: number;
      };
      embedding_hnsw_100k?: {
        n_vectors: number;
        dim: number;
        build_s: number;
        recall_at_100: number;
        latency: LatencyStats;
      };
    };
    T2?: {
      kind: string;
      n_compounds_fp: number;
      fp_size_gb: number;
      memmap_write_s: number;
      similarity: {
        c_extension?: LatencyStats;
        numpy_single_query_ms?: number;
        speedup_vs_numpy?: number;
      };
    };
    T3?: {
      kind: string;
      n_compounds_fp: number;
      fp_size_gb: number;
      memmap_write_s: number;
      similarity: {
        c_extension?: LatencyStats;
      };
    };
  };
}

export interface DriftReport {
  model_name: string;
  evaluated_at: string;
  prediction_psi: number;
  descriptor_psi: Record<string, number>;
  novel_scaffold_rate: number;
  out_of_domain_rate: number;
  alert_triggered: boolean;
  alerts: string[];
}

export interface ModelEntry {
  model_name: string;
  version: string;
  stage: string;
  data_version: string;
  split_method: string;
  git_sha: string;
  created_at: string;
  n_train: number;
  n_val: number;
  n_test: number;
  metrics: Record<string, number>;
  metric_cis: Record<string, [number, number]>;
  model_card_path: string;
  monitoring: {
    in_distribution: DriftReport;
    shifted_probe: DriftReport;
  };
}

export interface MlopsArtifact {
  generated_at: string;
  models: ModelEntry[];
}

export interface GateCriterion {
  name: string;
  passed: boolean;
  measured: number | string | boolean;
  threshold: number | string | boolean;
  message: string;
}

export interface GateArtifact {
  evaluated_at: string;
  criteria_path: string;
  all_passed: boolean;
  chemstore_backend: string;
  metrics: Record<string, number | string | boolean>;
  criteria: GateCriterion[];
}

export interface HistorySnapshot {
  date: string;
  evaluated_at: string;
  all_passed: boolean;
  passed_criteria: number;
  total_criteria: number;
  routing_accuracy: number | null;
  smiles_validity: number | null;
  chemstore_t0_p95_ms: number | null;
  chemstore_backend: string | null;
  max_loop_cost_usd: number | null;
}

export interface HistoryArtifact {
  generated_at: string;
  snapshots: HistorySnapshot[];
}
