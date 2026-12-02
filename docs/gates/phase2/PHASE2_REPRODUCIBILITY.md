# Phase 2 reproducibility

Use the repository root as the working directory. The annotation `phase2-baseline-v1.0.0` identifies this source snapshot. Restore the original generated inputs at the paths and hashes in the [artifact index](PHASE2_ARTIFACT_INDEX.md). Most generated files remain external to Git. The source audio volume was mounted read-only and the gate requires that operating mode.

```bash
git switch --detach phase2-baseline-v1.0.0
export UV_CACHE_DIR="$PWD/.uv-cache"
export HF_HOME="$PWD/models/huggingface" XDG_CACHE_HOME="$PWD/cache"
uv sync --locked --python 3.12.14
mkdir -p experiments reports/phase2
cp docs/gates/phase2/frozen_phase1.yaml experiments/frozen.yaml
cp docs/gates/phase2/frozen_calibration.json reports/phase2/calibration.json
uv run --locked python scripts/setup_models.py
scripts/phase2_gate.sh
```

The two copy steps are for restoring missing files in a clean checkout. In an existing workspace verify the files with `cmp` before using them. Restore `metadata/`, `embeddings/`, and the retained Phase 1 and Phase 2 evidence from the original workspace or an evidence backup. Model downloads require the pinned checkpoint sources to remain accessible. Verify downloaded files against the fingerprints. A clone alone contains the code, lockfiles, two frozen small configs, and gate evidence summaries.

The replay checks two complete CPU refinements against the archived outputs and each other after canonicalizing label identities. It recomputes all complete, fixed and own-accepted metrics and reruns the cached regression. It checks original outer-fold split membership and retains the original fold results. It does not refit fold calibrations or regenerate embeddings from raw audio. A fresh environment rebuild, cold extraction equivalence, cross-device determinism and untouched-population generalization were outside the executed gate.

See [verification summary](verification_summary.json) for exact commands, exit codes and durations. Detailed logs and replay outputs are under `reports/gates/phase2/`. Package versions, hardware and external source commits are in [repository audit](repository_audit.json). The dataset check compares all recorded paths, sizes and modification times and independently rehashes the same 200 sampled audio files before and after the replay.
