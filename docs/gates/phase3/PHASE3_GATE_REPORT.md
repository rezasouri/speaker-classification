# Phase 3 gate

| Decision | Status | Evidence |
|---|---|---|
| Engineering correctness | PASS | Complete unit suite, Ruff, Pyright, both lockfiles, six real models, exact 21,187-row production/archival table equality and source integrity checks. |
| Scientific evaluation integrity | PASS | Full denominators retained, oracle separated, duplicate-screened speaker folds, deterministic nested replay, no external independence claimed. |
| Clustering performance | FAIL | Complete recall 97.1696% misses 98%. Precision, pair F1, B³ F1, ARI and coverage pass their original thresholds. |
| Confidence reliability | PARTIAL | Non-probabilistic evidence is explicit. The experimental calibrator lacks adequate support for production probabilities. |
| Unknown-speaker discovery | PARTIAL | Inference has no true-K input. Four unresolved candidate groups, four fragmented reference identities and no demonstrated genuine singleton confirmation. |
| Raw-audio reproducibility | PARTIAL | Fresh CPU/CUDA checks on 32 clips and six models, matching four-cluster partitions. Full unlabeled input re-read and cached production replay also matched. |
| External generalization | UNVERIFIED | No independent Persian recording population was available for a licensed test. |
| Production readiness | FAIL | Full-population recall and independent transfer remain unresolved. |

The git baseline is the annotated Phase 2 tag at bbf77631a7ef04b0b593fdc6c4a7d633b5281c2d. The separate development branch preserves rollback. The original targets, reference partitions and reports were retained. No production release tag was created.
