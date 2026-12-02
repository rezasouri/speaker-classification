#!/usr/bin/env bash
set -euo pipefail

export UV_CACHE_DIR="$PWD/.uv-cache"
export HF_HOME="$PWD/models/huggingface" XDG_CACHE_HOME="$PWD/cache"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python_bin=.venv/bin/python

"$python_bin" -u scripts/phase2_run.py > reports/phase2/full_execution.log 2>&1
"$python_bin" -u scripts/phase2_full_ablations.py > reports/phase2/full_ablations.log 2>&1
"$python_bin" -u scripts/phase2_integrity.py > reports/phase2/source_integrity.log 2>&1
"$python_bin" -m pytest -q > reports/phase2/pytest.log 2>&1
.venv/bin/ruff check --select E4,E7,E9,F,I,UP,B src scripts tests > reports/phase2/ruff.log 2>&1
.venv/bin/pyright --pythonpath "$python_bin" src > reports/phase2/pyright.log 2>&1
"$python_bin" -u scripts/phase2_report.py
sed -i 's/| Full model cache and frozen whole-dataset refinement | IN_PROGRESS | Resumable extraction under reports\/phase2 |/| Full model cache and frozen whole-dataset refinement | PASSED | Frozen decisions, full model cache and source integrity verified |/' docs/IMPLEMENTATION_STATUS.md
sed -i 's/| Full descriptive ablations and reporting | IN_PROGRESS | Runs start after full extraction |/| Full descriptive ablations and reporting | PASSED | See reports\/phase2\/FINAL_PHASE2_REPORT.md |/' docs/IMPLEMENTATION_STATUS.md
