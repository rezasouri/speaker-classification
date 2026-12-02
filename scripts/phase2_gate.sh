#!/usr/bin/env bash
set -u
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export UV_CACHE_DIR="$PWD/.uv-cache"
out=reports/gates/phase2
mkdir -p "$out"
printf 'step\texit_code\telapsed_ms\tcommand\n' > "$out/commands.tsv"
failed=0
run() {
    local step="$1" start end rc
    shift
    start=$(date +%s%3N)
    "$@" > "$out/$step.log" 2>&1
    rc=$?
    end=$(date +%s%3N)
    printf '%s\t%s\t%s\t%s\n' "$step" "$rc" "$((end-start))" "$*" >> "$out/commands.tsv"
    if (( rc != 0 )); then failed=1; fi
}
run source_before .venv/bin/python scripts/phase2_gate_data.py before
run lock uv lock --check --offline
run worker_lock uv lock --check --offline --project configs/titanet-worker
run pytest .venv/bin/python -m pytest -q -ra
run ruff .venv/bin/ruff check --select E4,E7,E9,F,I,UP,B src scripts tests
run pyright .venv/bin/pyright --pythonpath .venv/bin/python src
run phase1_regression .venv/bin/python scripts/phase2_gate_data.py phase1_regression
run replay .venv/bin/python scripts/phase2_gate_data.py replay
run source_after .venv/bin/python scripts/phase2_gate_data.py after
exit "$failed"
