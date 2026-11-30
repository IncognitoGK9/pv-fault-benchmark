#!/bin/bash
# start_review_r1.sh: reproduce on this Mac the analyses added for the IEEE Access
# revision (R1), with the clean environment built by run_all.sh (~/.venvs/pv-fault).
# Keep the Mac plugged in and the lid open. About 1 to 2 hours with 6 jobs.
#
# Results go to results/review_r1/ (the results used in the R1 manuscript). Finished
# model-fold tasks are skipped, so delete that folder first for a full re-run. Compare with
# the Linux run in results/review_r1_cloud_check/:
#     python review_r1_compare.py
# Progress:  tail -f results/logs/review_r1.out
#
# Optional: the full-record evaluation needs the raw file
# dt2_electrical_production_inverter_1_with_faults.csv. Give its folder as RAW_DIR, e.g.
#     RAW_DIR="$HOME/TWA_data/reunion" bash start_review_r1.sh
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV PYTHONSTARTUP CONDA_PREFIX
export PYTHONNOUSERSITE=1
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR"
PY="${PV_VENV:-$HOME/.venvs/pv-fault}/bin/python"
if ! "$PY" -c 'import numpy, pandas, scipy, sklearn, imblearn, xgboost' >/dev/null 2>&1; then
  echo "Environment not found at $PY. Run 'bash start_runs.sh' once first (it builds it), or set PV_VENV."; exit 1
fi
mkdir -p results/logs
export REVISION_JOBS="${REVISION_JOBS:-6}"
export REVIEW_R1_DIR="${REVIEW_R1_DIR:-review_r1}"
RAW_DIR="${RAW_DIR:-$HOME/TWA_data/reunion}"
RUN='"$PY" review_r1_nested.py --self-check &&
     "$PY" review_r1_nested.py --design main --search draw15 --jobs "$REVISION_JOBS" &&
     "$PY" review_r1_nested.py --design balanced --search exhaustive --jobs "$REVISION_JOBS" &&
     "$PY" review_r1_checks.py'
if [ -f "$RAW_DIR/dt2_electrical_production_inverter_1_with_faults.csv" ]; then
  RUN="$RUN && \"\$PY\" review_r1_stream.py \"$RAW_DIR/dt2_electrical_production_inverter_1_with_faults.csv\""
fi
export PY
if command -v caffeinate >/dev/null 2>&1; then
  nohup caffeinate -dimsu bash -c "$RUN" > results/logs/review_r1.out 2>&1 &
else
  nohup bash -c "$RUN" > results/logs/review_r1.out 2>&1 &
fi
echo "Started (pid $!). Progress: tail -f results/logs/review_r1.out   Results: results/$REVIEW_R1_DIR/"
