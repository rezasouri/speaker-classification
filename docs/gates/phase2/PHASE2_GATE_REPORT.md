# Phase 2 gate report

**Baseline freeze: PASS. Production acceptance: FAIL.**

| Acceptance criterion | Result | Evidence |
| --- | --- | --- |
| Audit and preserve repository | PASS | Initially an unborn `master` branch with no staged or tracked changes and no remote. The source review is recorded in [repository audit](repository_audit.json). |
| Freeze exact configuration and calibration | PASS | Historical checksum verification passed. A byte-identical calibration copy and the original Phase 1 settings are preserved alongside this report. |
| Verify Phase 1 and Phase 2 reported metrics | PASS | Recomputed full, fixed and own-accepted comparisons match the retained result. The 600-file regression also matched. |
| Verify deterministic cached replay | PASS | Two full replays matched the stored confirmed and candidate partitions and each other. Statuses, scores within tolerance, and merge and reassignment histories matched. |
| Outer-fold methodology and retained results | PASS | Speaker, audio ID and fingerprint disjointness verified per fold. Historical scoring retained. No new calibration was fitted. |
| Unit, integration, and static checks | PASS | 27 tests passed. Ruff and Pyright passed. Both dependency lock checks passed. |
| Model, embeddings and source protection | PASS | Checkpoint hashes and 12 vector archives verified. Source mounted read-only. Complete metadata inventory and 200 content hashes matched before and after. |
| Preserve issues and handoff | PASS | [Issue registry](PHASE2_KNOWN_ISSUES.md), [handoff](PHASE2_HANDOFF.md), [reproduction](PHASE2_REPRODUCIBILITY.md) and [artifact index](PHASE2_ARTIFACT_INDEX.md). |
| Push and verify remote | NOT APPLICABLE | No existing Git remote. No remote was configured or contacted. |

## Production targets

| Original Phase 2 criterion | Observed on all 21,187 recordings | Gate result |
| --- | ---: | --- |
| Pairwise precision ≥ 99% | 99.989% | PASS |
| Pairwise recall ≥ 98% | 94.899% | FAIL |
| Pairwise F1 ≥ 98% | 97.378% | FAIL |
| B-Cubed F1 ≥ 97% | 96.813% | FAIL |
| ARI ≥ 0.97 | 0.9713 | PASS |
| Coverage ≥ 95% | 96.913% | PASS |
| Substantial reduction in singletons | 782 to 0 | PASS |
| Substantial reduction in confirmed groups without known K | 900 to 24 | PASS, residual splits remain |

Independent speaker and session transfer are unverified. Assignment probability remains unavailable. No architecture, thresholds, model selection or reassignment code was changed. See [verification summary](verification_summary.json) and [baseline](PHASE2_BASELINE.md).
