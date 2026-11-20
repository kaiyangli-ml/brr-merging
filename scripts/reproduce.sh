#!/usr/bin/env bash
# Run every (arm, operator) of a setting on the listed GPUs, one run per GPU at a time.
# Usage: GPUS="0 1" bash scripts/reproduce.sh <bb> <K> "<ops>" "<rules>" "<seeds>"
#   e.g. GPUS="0" bash scripts/reproduce.sh b32 10 "tsvm" "D1 D12 D72" "0"          # the README example
#        GPUS="0 1 2 3" bash scripts/reproduce.sh b32 10 "ta tsvm iso ace" "D1 D12 D72 FM" "0 1 2 3 4"
# rules: D1 = shared grouping, D12 = BRR-layer, D72 = BRR-matrix, FM = FlexMerge (one run, seed 0), CM = Channel Merging
# (its own TA-style rule; the operator list is ignored). Logs: $BRR_OUT/logs/. Finished runs are skipped.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
OUT=${BRR_OUT:-$ROOT/outputs}; mkdir -p "$OUT/logs"
BB=$1; K=$2; OPS=$3; RULES=$4; SEEDS=$5; read -r -a G <<< "${GPUS:-0}"
jobs=()
for r in $RULES; do for s in $SEEDS; do
  [ "$r" = FM ] && [ "$s" != 0 ] && continue
  arm=${BB}_N100K${K}_${r}_s${s}
  if [ "$r" = CM ]; then jobs+=("cm $arm"); else for op in $OPS; do jobs+=("$op $arm"); done; fi
done; done
i=0
for j in "${jobs[@]}"; do
  set -- $j; op=$1; arm=$2; run=${arm}__${op}
  if [ -n "$(ls "$OUT/test/$run" 2>/dev/null | head -1)" ] && [ -f "$OUT/selected/$run.json" ] && \
     [ "$(ls "$OUT/test/$run" | wc -l)" -ge 100 ]; then echo "done $run"; continue; fi
  while true; do                                   # wait for a free slot
    for g in "${G[@]}"; do
      if [ ! -f "$OUT/logs/.busy_$g" ]; then
        touch "$OUT/logs/.busy_$g"
        if [ "$op" = cm ]; then cmd=(python -m brr.channel_merging --arm "$arm" --mode all)
        else cmd=(python -m brr.merge_eval --arm "$arm" --op "$op" --mode all); fi
        ( CUDA_VISIBLE_DEVICES=$g "${cmd[@]}" > "$OUT/logs/$run.log" 2>&1; echo "$run exit $?"; rm -f "$OUT/logs/.busy_$g" ) &
        echo "start $run on GPU $g"; sleep 2; continue 3
      fi
    done
    sleep 20
  done
done
wait
echo "all done"; python scripts/summarize.py --no-storage
