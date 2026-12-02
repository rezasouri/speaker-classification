#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR="$PWD/.uv-cache"
export HF_HOME="$PWD/models/huggingface"
export XDG_CACHE_HOME="$PWD/cache"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p reports
uv run --locked speaker-classification audit --config configs/benchmark.yaml > reports/audit-run.log 2>&1
uv run --locked speaker-classification extract --config configs/benchmark.yaml --device auto > reports/extract-run.log 2>&1
uv run --locked speaker-classification benchmark --config configs/benchmark.yaml > reports/benchmark-run.log 2>&1
uv run --locked speaker-classification evaluate --config configs/benchmark.yaml --split test > reports/test-run.log 2>&1
uv run --locked speaker-classification describe --config configs/production.yaml --device auto > reports/descriptive-run.log 2>&1
uv run --locked speaker-classification robustness --config configs/benchmark.yaml --device auto > reports/robustness-run.log 2>&1
uv run --locked speaker-classification report
