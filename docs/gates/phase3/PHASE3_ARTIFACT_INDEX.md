# Phase 3 evidence

The root for local research evidence is reports/phase3. The file verified_artifact_hashes.json records SHA-256 digests. The Git repository retains source, configuration, gate documentation and selected aggregate reports. Large tables, diagnostic histories, individual speaker and audio paths stay in the local workspace.

| Question | Artifact |
|---|---|
| Overall results, design and limitations | FINAL_PHASE3_REPORT.md, AUTONOMOUS_AUDIT_REPORT.md, ROOT_CAUSE_ANALYSIS.md, LITERATURE_REVIEW.md |
| Ceiling and exact pair accounting | ORACLE_PERFORMANCE_CEILING.md, oracle_bounds.json, pair_error_taxonomy.csv |
| Fair populations and uncertainty | baseline_vs_phase3.csv, final_test_metrics.json, grouped_intervals.json, nested_evaluation_results.csv |
| Six models and short-speech behavior | model_comparison.csv, model_error_correlation.csv, duration_analysis.csv, rejected_audio_analysis.csv, phase3_wave.csv, phase3_trim.csv |
| Conservative verification and alternatives | ensemble_comparison.csv, nested_verifier_fusion.csv, ablation_results.csv, open_set_results.csv, recovered_audio_results.csv |
| Core scale, contamination and fragments | graph_diagnostics.json, graph_replay/scaling_analysis.csv, clustering_comparison.csv, false_merges.csv, false_splits.csv |
| Decisions and anonymous labels | decision_history.parquet, final_speaker_labels.csv, final_speaker_labels.parquet, final_cluster_summary.csv, unresolved_samples.csv |
| Confidence, transfer and stress | confidence_calibration.csv, confidence_summary.json, figures/short_proposals.png, robustness_results.csv, leakage.json |
| Implementation and reproducibility | experiment_registry.parquet, independent_checks.json, reproducibility_results.json, raw_partition_parity.json, full_cli_verification.json, baseline_replay/ |
