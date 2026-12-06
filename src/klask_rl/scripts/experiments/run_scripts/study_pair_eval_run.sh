#!/bin/bash
# Runs INSIDE the allgpus container. Pre-registered pair readout of the R2 vs V3 seed study (README r2_vs_v3_seeds):
# for each SEED in SEEDS (default "0 1 2"), waits until r2_sSEED and v3_sSEED both have checkpoint_500000.pt, then plays
# R2 vs V3 at 500k and 250k (zeroed, 100 games) ON CPU (tournament --device cpu; no GPU), from the code copy $C.
#   SEEDS="0 1 2" setsid nohup bash scripts/experiments/run_scripts/study_pair_eval_run.sh > /dev/null 2>&1 &
# Output: logs/experiments/study_pair_eval/s<SEED>/ (RUN.log, config.yaml, preflight/, tournament/). Skips done pairs.
SEEDS=${SEEDS:-0 1 2}; C=${C:-/opt/klask_study_eval}; L=/workspace/klask_rl/logs; T=$L/dreamer/training/r2_vs_v3_5bar
PY=/workspace/isaaclab/_isaac_sim/python.sh; CPUS=${CPUS:-16-35}; THREADS=${THREADS:-20}
cd $C || exit 1
for SEED in $SEEDS; do
  OUT=$L/experiments/study_pair_eval/s$SEED; mkdir -p $OUT; LOG=$OUT/RUN.log
  say() { echo "$(date -u '+%F %T') $*" | tee -a $LOG; }
  [ -f $OUT/tournament/summary.json ] && { say "s$SEED already done"; continue; }
  say "waiting for checkpoint_500000.pt of r2_s$SEED and v3_s$SEED"
  until [ -f $T/r2_s$SEED/checkpoint_500000.pt ] && [ -f $T/v3_s$SEED/checkpoint_500000.pt ]; do sleep 120; done
  sleep 180  # let the last checkpoint finish writing
  sed "s/SEED/$SEED/g" $C/scripts/tournament/configs/eval_study_pair_template.yaml > $OUT/config.yaml
  say "start s$SEED on CPU ($CPUS), code $(cat $C/CODE_VERSION)"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$THREADS PYTHONPATH=$C/source/klask_rl nice -n 10 taskset -c $CPUS \
    "$PY" scripts/tournament/run_tournament.py --config $OUT/config.yaml --device cpu --output $OUT/tournament \
    > $OUT/tournament.log 2>&1
  say "tournament exit $?; summary: $(ls $OUT/tournament/summary.json 2>/dev/null)"
done
