#!/bin/bash
# Runs every job of analysis/full_rerun.py (8 splits, T=3000). Usage, from the repository root:
#   bash analysis/run_full_rerun.sh OUTDIR [WORKERS] [STAGES]
# STAGES is any of "base ours pareto tradeoff capped" (default: the first three, in that order). Jobs that already
# finished are skipped and interrupted jobs resume, so the script can simply be started again.
OUT=${1:?output directory}; WORKERS=${2:-4}; STAGES=${3:-"base ours pareto"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RERUN_LOCAL=${RERUN_LOCAL:-/tmp/full_rerun}
mkdir -p "$OUT/done" "$RERUN_LOCAL/logs"
JOBS=$RERUN_LOCAL/jobs.txt; : > "$JOBS"
SEEDS="0 1 2 3 4 5 6 7"
for st in $STAGES; do
  case $st in
    base) for s in $SEEDS; do for d in Heart Credit COMPAS Communities; do echo "base $d $s" >> "$JOBS"; done; done ;;
    ours) for s in $SEEDS; do
        for f in 1,1 1,0 1,0.5 0.5,1; do echo "ours Heart $f $s" >> "$JOBS"; done
        for f in 1,1,1,1 1,1,0,0 1,0.5,0,0 0.25,0.5,1,1 1,1,0.1,0.1; do echo "ours Credit $f $s" >> "$JOBS"; done
        for f in 1,1,1,1 0,1,0.75,0 0.25,1,1,0.25 1,0.5,0.5,1 1,1,0,0; do echo "ours COMPAS $f $s" >> "$JOBS"; done
        echo "ours Communities 1,1,1,1 $s" >> "$JOBS"
      done ;;
    pareto) for s in $SEEDS; do
        for d in Heart Credit COMPAS Communities; do echo "pareto_base $d $s" >> "$JOBS"; done
        echo "pareto_ours Heart 0.5,1 0.5 $s" >> "$JOBS"
        echo "pareto_ours Credit 1,0.5,0,0 3 $s" >> "$JOBS"
        echo "pareto_ours COMPAS 0.25,1,1,0.25 0.5 $s" >> "$JOBS"
        echo "pareto_ours Communities 1,1,1,1 1 $s" >> "$JOBS"
        echo "pareto_ours COMPAS 0.25,1,1,0.25 3 $s" >> "$JOBS"
      done ;;
    tradeoff) for s in $SEEDS; do   # constrained runs on the bounds that bind (accuracy versus fairness), tau = 3
        echo "tradeoff COMPAS 1,0.5,0.5,1 3 $s" >> "$JOBS"
        echo "tradeoff Credit 1,0.5,0,0 3 $s" >> "$JOBS"
        echo "tradeoff Credit 0.25,0.5,1,1 3 $s" >> "$JOBS"
        echo "tradeoff Heart 1,0.5 3 $s" >> "$JOBS"
      done ;;
    capped) for s in $SEEDS; do   # capped regulator with the heuristic oracle: sweep over alpha at tau = 3
        for f in 1,0.5,0,0 1,1,0,0 0.25,0.5,1,1 1,1,1,1; do echo "capped Credit $f 3 $s" >> "$JOBS"; done
        echo "capped COMPAS 0.25,1,1,0.25 3 $s" >> "$JOBS"
      done ;;
  esac
done
run_one() {
  tag=$(echo "$*" | tr ' ' '_')
  [ -f "$OUT/done/$tag" ] && return 0
  python analysis/full_rerun.py "$@" "$OUT" 3000 > "$RERUN_LOCAL/logs/$tag.log" 2>&1 && touch "$OUT/done/$tag"
}
export -f run_one; export OUT
xargs -P "$WORKERS" -I{} bash -c 'run_one {}' < "$JOBS"
date -u +%FT%TZ > "$OUT/finished_$(echo $STAGES | tr ' ' '_')"
