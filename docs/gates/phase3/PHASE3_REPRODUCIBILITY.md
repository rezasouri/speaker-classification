# Reproduction

Run from the repository root with the original dataset mounted read-only and the six pinned checkpoints present. The archival research commands require the Phase 2 manifests and embeddings listed in the Phase 2 artifact index. The production command needs an unlabeled audio directory, model checkpoints and the two frozen configuration files in docs/gates/phase2.

```bash
export UV_CACHE_DIR="$PWD/.uv-cache" XDG_CACHE_HOME="$PWD/cache"
export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$PWD/cache/matplotlib"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
uv lock --check --offline
uv lock --check --offline --project configs/titanet-worker
.venv/bin/python scripts/phase3_oracle.py
.venv/bin/python scripts/phase3_short.py
.venv/bin/python scripts/phase3_vad.py
.venv/bin/python scripts/phase3_run.py --archive --output reports/phase3
.venv/bin/python scripts/phase3_study.py
.venv/bin/python scripts/phase3_stress.py
.venv/bin/python scripts/phase3_residuals.py
.venv/bin/python scripts/phase3_open_set.py
.venv/bin/python scripts/phase3_taxonomy.py
.venv/bin/python scripts/phase3_evidence.py
.venv/bin/python scripts/phase3_parity.py
.venv/bin/python scripts/phase2_diagnostics.py --output reports/phase3/graph_replay
.venv/bin/python -m pytest -q
.venv/bin/ruff check --select E4,E7,E9,F,I,UP,B src scripts tests
.venv/bin/pyright --pythonpath .venv/bin/python src
```

Production invocation, replacing the input path with the collection to label:

```bash
.venv/bin/python scripts/phase3_run.py --dataset /path/to/unlabeled/audio --config configs/production_phase3.yaml --output reports/my_phase3_run --device cuda
```

Use a separate output directory per concurrent run. Content-addressed vectors can be reused after interruption; per-run model indexes are isolated. Output tables contain anonymous IDs, status, pair evidence, cluster cohesion where available and minimum recovery cosine. The assignment probability column is intentionally empty. The private evidence includes file paths and must remain local.

Additional gate commands:

```bash
.venv/bin/python scripts/phase3_fusion.py
.venv/bin/python scripts/phase3_leakage.py
.venv/bin/python scripts/phase3_full_fresh.py
.venv/bin/python scripts/phase3_run.py --dataset /media/nobka/3444409f-f61c-4c3e-80c1-d62151c24c04/sound_data --output reports/phase3/full_cli --device cuda
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/phase3_validate.py
.venv/bin/python scripts/phase3_gate.py
```

The full fresh script uses a new cache namespace for this campaign. Reruns resume partial progress. The representative script directly invokes all six model adapters on raw waveforms each run and bypasses both segment and vector caches. Numerical parity requires cosine at least 0.999 and separate partition/status equality.

Run `.venv/bin/python scripts/phase3_open_set.py --specialist-ablation` to reproduce the ERes2NetV2 substitutions on known and deliberately absent identities.

Run `.venv/bin/python scripts/phase3_neural_vad.py` to benchmark corrected Silero preprocessing on the 587 frozen rejects. For an independent labeled collection, run the production CLI on the audio directory and score the resulting Parquet with `scripts/phase3_external_score.py --dataset ROOT --predictions PREDICTIONS --reference REFERENCE.csv --output METRICS.json`. The reference CSV requires one row per recording and the columns relative_path and speaker. The scorer was checked against all 21,187 existing recordings.
