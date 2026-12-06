#!/bin/bash
# Pixel DreamerV3 from scratch for the real 5-bar table, with the sim-to-real fixes (config-sprite-v3-5bar-s2r.yaml).
# One arm per call, one GPU per arm, inside the allgpus container from a code copy:
#   ARM=vel|posvel|ownstate GPU=<i> ACT=<actuator checkpoint> setsid nohup bash scripts/experiments/run_scripts/v3_5bar_s2r_run.sh > /dev/null 2>&1 &
# Arms (only these differ):
#   vel       velocity commands, images only
#   posvel    position + velocity actions (env.action_mode position_velocity)
#   ownstate  velocity commands, images + the own peg's undelayed (encoder) state; the state is not delayed
# Waits until the GPU's used memory is below FREE_MIB, then trains; the trainer resumes from <logdir>/latest.pt (+ its
# saved buffer) whenever that exists, so a restart after a crash (up to MAX_RESTARTS) continues the run.
# STATUS lines: $T/STATUS. Console: $T/$NAME.launch.log and <logdir>/console.log.
# Env: ARM, GPU, ACT (required); C (code copy), FREE_MIB, STEPS, MB (micro-batch), MAX_RESTARTS, WANDB_MODE,
# EXTRA (more Hydra overrides), NAME, T, DRY_RUN=1 (print the command only).
set -u
ARM=${ARM:?vel, posvel or ownstate}
GPU=${GPU:?GPU index}
ACT=${ACT:?actuator network checkpoint}
C=${C:-$(cd "$(dirname "$0")/../../.." && pwd)}
FREE_MIB=${FREE_MIB:-4000}
STEPS=${STEPS:-3000000}
MB=${MB:-10}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RESTART_SLEEP=${RESTART_SLEEP:-180}
WANDB_MODE=${WANDB_MODE:-online}
EXTRA=${EXTRA:-}
DRY_RUN=${DRY_RUN:-0}
NAME=${NAME:-s2r_$ARM}
T=${T:-/workspace/klask_rl/logs/dreamer/training/v3_5bar_s2r}
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
D=$T/$NAME
case $ARM in
  vel) ARM_ARGS=() ;;
  posvel) ARM_ARGS=(env.action_mode=position_velocity) ;;
  ownstate) ARM_ARGS=(env.own_state_only=true env.encoder.mlp_keys=policy env.decoder.mlp_keys=policy
                      "env.observation_delay.delayed_keys=[image,opponent_image]") ;;
  *) echo "unknown ARM $ARM" >&2; exit 1 ;;
esac
[ -f "$ACT" ] || { echo "actuator checkpoint $ACT missing" >&2; exit 1; }
mkdir -p "$T"
status() { echo "$(date -u) $NAME: $*" >> "$T/STATUS"; }
cd "$C" || { echo "no code copy $C" >&2; exit 1; }
if [ "$DRY_RUN" != 1 ] && pgrep -f "train_dreamer.py.*logdir=$D( |$)" > /dev/null; then
  status "a trainer with logdir=$D is already running; not started"; exit 1
fi
CMD=(env PYTHONPATH=$C/source/klask_rl WANDB_MODE=$WANDB_MODE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$PY" scripts/dreamer/train_dreamer.py --device cuda:$GPU --config-name=config-sprite-v3-5bar-s2r
  wandb_name=v3_5bar_s2r_$NAME logdir=$D device=cuda:$GPU sim_device=cuda:$GPU "train_devices=[cuda:$GPU]"
  micro_batch_size=$MB env.steps=$STEPS env.actuator_model.checkpoint=$ACT "${ARM_ARGS[@]}")
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && CMD+=($EXTRA)
if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "${CMD[@]}"; exit 0; fi
tries=0
while true; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")" -lt "$FREE_MIB" ]; do sleep 60; done
  if [ -f "$D/latest.pt" ]; then how="resume from its own latest.pt + saved buffer"; else how="from scratch"; fi
  status "starting on cuda:$GPU (try $tries; $how; arm $ARM; actuator $ACT; code $(cat "$C/CODE_VERSION" 2>/dev/null); end $STEPS)"
  "${CMD[@]}" >> "$T/$NAME.launch.log" 2>&1
  code=$?
  step=$(ls "$D"/checkpoint_*.pt 2>/dev/null | sed 's/.*checkpoint_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  status "exited (code $code, last checkpoint ${step:-none})"
  if [ "${step:-0}" -ge "$STEPS" ]; then status "finished"; break; fi
  tries=$((tries + 1)); [ $tries -gt "$MAX_RESTARTS" ] && { status "giving up after $MAX_RESTARTS restarts"; break; }
  sleep "$RESTART_SLEEP"
done
