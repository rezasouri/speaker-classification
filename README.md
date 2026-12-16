# Automatic speaker clustering

Local, unknown-K grouping of recordings by voice. Discovered IDs are anonymous and scoped to the input collection. The dataset is opened for reading. Generated files live under this project.

## Customer release 1.0.0

See the [Persian installation and usage guide](docs/CUSTOMER_FA.md). Run from the extracted directory on Linux x86_64.

```bash
./install.sh
./run.sh --check --dataset /path/to/audio --output /path/to/results
./run.sh --dataset /path/to/audio --output /path/to/results --resume
```

Build the customer-only archive and SHA-256 file with `python3.12 scripts/package_release.py`. Use the full repository for the development workflows below.

## Set up

Run these commands from the project directory. Python 3.12, Git, curl, FFmpeg and uv are required. The locked Linux x86-64 environment uses CUDA 12.8 wheels and also works with `--device cpu`.

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
export HF_HOME="$PWD/models/huggingface"
export XDG_CACHE_HOME="$PWD/cache"
uv sync --locked
uv run --locked python scripts/setup_models.py
```

See the model cards and repository documentation for training domain, usage terms and model architecture.

- [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- [NVIDIA TitaNet-Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)
- [WeSpeaker ResNet293-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM)
- [3D-Speaker CAM++ and ERes2NetV2](https://github.com/modelscope/3D-Speaker)
- [Microsoft WavLM Base Plus for Speaker Verification](https://huggingface.co/microsoft/wavlm-base-plus-sv)

## Benchmark and production

```bash
uv run --locked speaker-classification audit --dataset /path/to/labeled/audio
uv run --locked speaker-classification extract --config configs/benchmark.yaml --device auto
uv run --locked speaker-classification benchmark --config configs/benchmark.yaml
uv run --locked speaker-classification evaluate --config configs/benchmark.yaml --split test
uv run --locked speaker-classification describe --config configs/production.yaml --device auto
uv run --locked speaker-classification robustness --config configs/benchmark.yaml --device auto
uv run --locked speaker-classification report
```

The audit derives labels from the first directory level. A seeded subset of up to 120 unique-content recordings per speaker is used for model comparison. Production accepts flat or nested unlabeled directories. The default blind_merged method combines CAM++, ERes2NetV2, TitaNet and WeSpeaker, estimates a similarity cutoff from sampled pairs, clusters a reciprocal neighbor graph and merges similar centroids. It requires no local labels or calibration files. Groups need at least five recordings to seed a centroid.

```bash
uv run --locked speaker-classification cluster \
  --dataset /path/to/unlabeled/audio \
  --config configs/production.yaml \
  --device auto
```

For a single embedding per recording, add `--model wespeaker` to the cluster command. Choices are `wespeaker`, `campp`, `eres2netv2`, `titanet` and `all` (default). Single-model mode extracts only that model and uses its normalized vectors and automatic cosine threshold. Use `--output /path/to/results` to choose a parent directory (default `reports`). Every cluster invocation creates a separate `run-<date>-<time>-<id>` directory and prints its path. Open `report.html` locally for the Persian summary. Each speaker has an `SPK_0001`-style folder. The `UNKNOWN` folder includes uncertain, unreadable and insufficient-speech files. Audio is copied, so allow space for a second copy of the input per run. Duplicate filenames get unique names. Use `export_path` in the labels table to locate each copy. Generated runs are skipped when scanning a parent dataset.

If a required model fails, check `error.json`, `production_extraction.csv` and the TitaNet log when applicable. File-level errors appear in `status` and `detail`. A partial copy returns a nonzero exit code and records `copy_error`. The JSON summary includes the embedding archive path when retained.

Outputs include per-recording CSV and Parquet labels, cluster summaries, and an uncertainty listing. For the previous calibrated workflow, set `method: frozen` and provide the benchmark-generated `experiments/frozen.yaml`. Only this workflow uses `acceptance_threshold`. The content-addressed, atomic vector cache allows interrupted extraction to resume by repeating the command. Benchmark, production, robustness and descriptive vector collections have separate output paths and share the content cache. Model adapters execute sequentially.

### Cluster runtime options

- `--batch-size auto` (default) chooses an initial limit from available CUDA memory or CPU threads. Set a positive maximum such as `--batch-size 8` to override it. CUDA out-of-memory retries lower the limit for subsequent batches of that model.
- `--resume` saves content-keyed audio inspection results, shared segments and vectors. Repeat the command after interruption. Completed vectors are reused even in the default mode. Final clustering runs again.
- `--no-cache` bypasses saved intermediate data. Temporary segments and embedding archives are removed on normal exit. Existing caches and final reports are separate. Use either this option or `--resume`.
- Multi-model runs share preprocessed audio. Allow temporary disk space for up to about 640 KB per eligible recording with the default two five-second segments. Set `TMPDIR` to select a temporary volume.
- Progress and ETA are per scan or extraction stage. Use `--no-progress` to disable the bars. Extraction reports include cache hits and the final batch limit.

## Metrics

For the speaker-by-predicted-cluster contingency matrix (n_{ij}), let (a_i) and (b_j) be the row and column sums. Pairwise precision is the sum of (operatorname{choose}(n_{ij},2)) divided by the sum of (operatorname{choose}(b_j,2)). Recall uses the sum of (operatorname{choose}(a_i,2)) in the denominator. The false-merge and false-split rates are their complements. With zero predicted pairs, precision is zero when actual pairs exist and one otherwise. With zero actual pairs, recall is one.

B-Cubed averages (n_{ij}/b_j) and (n_{ij}/a_i) across recordings in each cell. Speaker-balanced B-Cubed averages within each true speaker before averaging across speakers. F1 uses the harmonic mean. Purity sums the maximum of each column and inverse purity sums the maximum of each row, each over recording count. Hungarian accuracy divides the maximum one-to-one assignment count by recording count. Coverage is the fraction with an assigned cluster. Rejected samples contribute distinct singleton labels to all-recording clustering metrics and are excluded from estimated count. Accepted-only metrics use the accepted subset. Relative count error is absolute count error divided by true count.

The ROC operating point closest to equal false acceptance and false rejection approximates EER. TAR at each FAR level uses the maximum observed true acceptance at or below that FAR. minDCF uses prior 0.01, unit costs and the normalized best operating point. Pairwise calibration uses balanced trials, so probabilities depend on that sampling prior. Recording confidence is a heuristic based on within-cluster cohesion and competing evidence. Sparse inference uses a related neighbor-based heuristic.

## Scale and files

Exact cosine matrices use (O(N^2)) memory below the configured limit. Above it, reciprocal top-K search builds a sparse graph with (O(NK + ND)) working storage, excluding HNSW index overhead. HNSW search is approximate on larger inputs, and Leiden partitions the graph without a speaker-count argument. Its behavior can diverge from the selected dense method.

Read [implementation status](docs/IMPLEMENTATION_STATUS.md) and `reports/FINAL_BENCHMARK_REPORT.md` for actual evidence and limitations.

## Phase 2 refinement

Phase two uses speech-duration filtering to build core clusters, validates global merge proposals in separate embedding spaces, and reassigns recordings using absolute evidence and the gap to the second candidate. Unresolved groups appear separately from confirmed speakers. Baseline commands and artifacts remain available under their original paths.

Run from the project directory with the original audit, model files and phase-one embedding caches available.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export HF_HOME="$PWD/models/huggingface" XDG_CACHE_HOME="$PWD/cache"
uv run --locked python scripts/phase2_diagnostics.py
uv run --locked python scripts/phase2_study.py
uv run --locked python scripts/phase2_extract.py
uv run --locked python scripts/phase2_run.py
uv run --locked python scripts/phase2_full_ablations.py
uv run --locked python scripts/phase2_report.py
```

For a new unlabeled collection, use the frozen phase-two configuration and its calibration file.

```bash
uv run --locked python scripts/phase2_run.py \
  --dataset /path/to/recordings --device cuda --output reports/new_collection
```

The pair verification evidence represents model scores calibrated on pair trials. The assignment probability column is intentionally empty until an assignment calibration can be supported on a separate population. For scale diagnosis, nested speaker grouping, and benchmark limits, read `reports/phase2/FINAL_PHASE2_REPORT.md`.

## Phase 2 engineering gate

The [gate report](docs/gates/phase2/PHASE2_GATE_REPORT.md) records the verified baseline freeze and the separate production acceptance decision. The [reproducibility guide](docs/gates/phase2/PHASE2_REPRODUCIBILITY.md) identifies the external evidence needed for replay.
