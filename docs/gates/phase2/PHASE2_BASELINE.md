# Frozen Phase 2 baseline

## Validated full population

| Metric | Phase 1 | Phase 2 |
| --- | ---: | ---: |
| Recordings | 21,187 | 21,187 |
| Confirmed clusters | 900 | 24 |
| Confirmed singletons | 782 | 0 |
| Pairwise precision | 99.999% | 99.989% |
| Pairwise recall | 87.451% | 94.899% |
| Pairwise F1 | 93.305% | 97.378% |
| B-Cubed F1 | 92.038% | 96.813% |
| ARI | 0.9270 | 0.9713 |
| Coverage | 97.229% | 96.913% |

The 20 reference speakers are used by evaluation. Predictions and exact unrounded results are recorded under `reports/gates/phase2/replay_1/`. The gate ran against both frozen prediction sets and reproduced the complete comparison table.

| Population | Phase 1 recordings / F1 | Phase 2 recordings / F1 | Scope |
| --- | --- | --- | --- |
| Complete | 21,187 / 93.305% | 21,187 / 97.378% | Shared full denominator |
| Fixed Phase 1 accepted | 20,600 / 95.509% | 20,600 / 99.588% | Shared denominator including 67 Phase 2 abstentions |
| Own accepted only | 20,600 / 95.509% | 20,533 / 99.871% | Different denominators |
| Original regression | 600 / 100% | 600 / 100% | Five previously exposed speakers |
| Outer folds | Separate retained Phase 2 experiment | Mean F1 99.544% | Four speaker-disjoint outer folds using the previously exposed population |

## Settings and checkpoints

[Production YAML](../../../configs/production_phase2.yaml) and [frozen calibration](frozen_calibration.json) retain the exact bytes verified against the original freeze checksums. Core speech minimum is 2 seconds, graph degree cap is 75, Leiden resolution is 0.5, strategy is WeSpeaker, prototype is robust, reassignment margin is 0.045, merge profile is moderate with multi-model verification, discovery is enabled and there are at most two iterations. The production refinement seed is 2026. Evaluation's outer split seed is 20261. The full embedding recipe is inherited from [Phase 1](frozen_phase1.yaml).

| Model | Checkpoint revision | Dimension |
| --- | --- | ---: |
| WeSpeaker ResNet293-LM | `6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83` | 256 |
| NVIDIA TitaNet-Large | `0dc382f40121a5fbd34db10a2bb04d826c2be6a8` | 192 |
| ERes2NetV2 | `v1.0.1` | 192 |
| CAM++ | `v1.0.2` | 512 |
| SpeechBrain ECAPA-TDNN | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` | 192 |
| Microsoft WavLM Base Plus SV | `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` | 512 |

All six full archives contain the same 20,600 unique recording IDs and all six development archives contain 2,307 vectors each. See [evidence manifest](evidence_manifest.json) for exact file hashes and [repository audit](repository_audit.json) for dependency and external source revisions. The embedding archive checks covered dimensions, finiteness and normalization.

## Resources

The original cached full refinement took 5.75 seconds on CPU and 1,262 MiB peak process RAM. Phase 2 supplementary extraction timings were 598 seconds for TitaNet, 445 for ERes2NetV2, 265 for CAM++, 143 for ECAPA and 393 for WavLM. The reused WeSpeaker full extraction had taken 1,901 seconds. The highest recorded main-process Torch VRAM reservation among those supplemental runs was 2,030 MiB for WavLM. The main-process metric omits the NeMo worker's own GPU allocation. The gate replay timings are in [verification summary](verification_summary.json).
