#!/usr/bin/env bash
# Run the Python statistics pipeline and render every notebook to HTML.
#   bash analysis/python/run_all.sh               # validation, six dataset reports, summary
#   bash analysis/python/run_all.sh Lu2025        # one dataset report (+ summary if all six exist)
# Outputs: results/py/reports/*.html, results/py/stats/. Each notebook also runs as a plain
# script (python <notebook>.py [--dataset X]) and opens with `marimo edit`.
set -euo pipefail
cd "$(dirname "$0")"
PY="${COORDGEOM_PYTHON:-$(conda info --base 2>/dev/null)/envs/coordgeom/bin/python}"
MARIMO="$(dirname "$PY")/marimo"
OUT=../../results/py/reports
mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"   # joblib parallelises over participants instead

render() {  # notebook, output name, extra args
  local nb=$1 out=$2; shift 2
  echo "== $out"
  "$MARIMO" export html "$nb" -o "$OUT/$out.html" -- "$@" 2>&1 | grep -viE "warn|semaphore" || true
  [ -s "$OUT/$out.html" ] || { echo "render failed: $nb"; exit 1; }
}

if [ $# -eq 0 ]; then
  render 00_validate.py 00_validate
  "$PY" - <<'EOF'
import json, sys
c = json.load(open("../../results/py/stats/validation.json"))
bad = [x["check"] for x in c if not x["passed"]]
print(f"validation: {len(c) - len(bad)}/{len(c)} checks passed")
sys.exit("FAILED: " + "; ".join(bad) if bad else 0)
EOF
  render 10_exploratory_sims.py 10_exploratory_sims   # exploratory, simulation only (DECISIONS.md section 4)
  set -- Foster2016_Exp1 Foster2016_Exp2 Foster2016_Exp3 Foster2017_Exp1 Phangwiwat2024 Lu2025
fi
for ds in "$@"; do
  render 01_dataset.py "01_$ds" --dataset "$ds"
  [ -s "../../results/py/stats/$ds/summary.json" ] || { echo "no summary for $ds"; exit 1; }
done
if [ "$(ls ../../results/py/stats/*/summary.json 2>/dev/null | wc -l)" -ge 6 ]; then
  render 02_confirmatory.py 02_confirmatory
fi
echo "done: $(ls "$OUT" | tr '\n' ' ')"
