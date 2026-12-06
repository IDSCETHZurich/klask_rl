#!/bin/bash
# Runs INSIDE the allgpus container. Evaluation of the 5-bar sim-to-real runs (v3_5bar_s2r) at one checkpoint STEP
# vs PPO-B, with FT-3.0M as the reference (scripts/tournament/configs/eval_s2r_vs_ppob_template.yaml). Waits until all
# three arms have checkpoint_STEP.pt and GPU $GPU has FREE_MIB free, then preflight + tournament from the code copy $C.
#   STEP=500000 GPU=3 bash scripts/experiments/run_scripts/s2r_eval_run.sh
# Output: logs/experiments/s2r_eval/<STEP>/ (RUN.log, config.yaml, preflight/, tournament/).
# PREFLIGHT_ONLY=1: plan and checks only (no GPU needed: CUDA_VISIBLE_DEVICES= is set, the GPU blocker is expected).
STEP=${STEP:?STEP=<checkpoint step>}; GPU=${GPU:-3}; FREE_MIB=${FREE_MIB:-6000}
C=${C:-/opt/klask_s2r_eval}; L=/workspace/klask_rl/logs; S2R=$L/dreamer/training/v3_5bar_s2r
OUT=$L/experiments/s2r_eval/$STEP; mkdir -p $OUT; LOG=$OUT/RUN.log
PY=/workspace/isaaclab/_isaac_sim/python.sh
say() { echo "$(date -u '+%F %T') $*" | tee -a $LOG; }
sed "s/STEP/$STEP/g" $C/scripts/tournament/configs/eval_s2r_vs_ppob_template.yaml > $OUT/config.yaml
cd $C || exit 1
if [ -n "$PREFLIGHT_ONLY" ]; then
  say "preflight only (step $STEP, code $(cat $C/CODE_VERSION))"
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$C/source/klask_rl "$PY" scripts/tournament/run_tournament.py --config $OUT/config.yaml \
    --device cuda:0 --output $OUT/preflight --preflight-only > $OUT/preflight.log 2>&1
  say "preflight exit $?: $OUT/preflight/preflight.json"
  exit 0
fi
say "waiting for checkpoint_$STEP.pt of vel, posvel, ownstate"
until [ -f $S2R/s2r_vel/checkpoint_$STEP.pt ] && [ -f $S2R/s2r_posvel/checkpoint_$STEP.pt ] && \
      [ -f $S2R/s2r_ownstate/checkpoint_$STEP.pt ]; do sleep 60; done
sleep 120  # let the last checkpoint finish writing
until [ $(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $GPU) - \
            $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU) )) -ge $FREE_MIB ]; do sleep 30; done
say "start on GPU $GPU ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $GPU) used), code $(cat $C/CODE_VERSION)"
PYTHONPATH=$C/source/klask_rl "$PY" scripts/tournament/run_tournament.py --config $OUT/config.yaml \
  --device cuda:$GPU --output $OUT/tournament > $OUT/tournament.log 2>&1
say "tournament exit $?; summary: $(ls $OUT/tournament/summary.json 2>/dev/null)"
