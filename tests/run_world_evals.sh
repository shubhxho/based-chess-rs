#!/usr/bin/env bash
# Run bundled EPD suites, optionally fetch public remote suites and run those too.
#
#   bash tests/run_world_evals.sh           # classic + strategic
#   FAST=1 bash tests/run_world_evals.sh    # classic only, fewer nodes
#   FETCH=1 bash tests/run_world_evals.sh   # also download cache/ suites
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-}
if [[ -z "${PY}" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi
ENGINE=${ENGINE:-"$ROOT/target/release/sable"}
OUT=${OUT:-"$ROOT/web/evals_last.json"}
WORKERS=${EPD_WORKERS:-2}

cargo build --release

if [[ "${FAST:-0}" == "1" ]]; then
  LIMIT=${LIMIT:-"nodes 8000"}
  SUITES=(tests/suites/classic.epd)
else
  LIMIT=${LIMIT:-"nodes 25000"}
  SUITES=(tests/suites/classic.epd tests/suites/strategic.epd)
fi

if [[ "${FETCH:-0}" == "1" ]]; then
  $PY tests/fetch_world_suites.py || true
  if [[ -d tests/suites/cache ]]; then
    while IFS= read -r f; do
      SUITES+=("$f")
    done < <(find tests/suites/cache -name '*.epd' -type f | sort)
  fi
fi

echo "== world evals  engine=$ENGINE  limit=$LIMIT"
$PY tests/epd_eval.py "$ENGINE" "${SUITES[@]}" --limit "$LIMIT" --workers "$WORKERS" --out "$OUT" --quiet-pass
