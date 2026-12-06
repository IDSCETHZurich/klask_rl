#!/bin/bash
# Table fine-tune ft_s2r12n_dynbp (config-sprite-r2-ft-s2r12n-dynbp.yaml, s2r12n 2026-10-31): IDENTICAL to ft_s2r12b_dynbp
# as actually run (same yaml and launcher, same start 5.0M -> 6.0M, seed 0, corner kicks, smoothness 0, replay 50/40/10,
# PFSP 100k) except env.ball_physics.learned: the learned ball model N of the sys-ID study (step 1; frozen file
# $C/ball_model/frozen_models.pt). Prepared, NOT run: Matias decides. Original s2r12b header:
# Table fine-tune ft_s2r12b_dynbp (config-sprite-r2-ft-s2r12b-dynbp.yaml, built 2026-10-30): the s2r12 table fine-tune
# with the sim-fidelity changes (serve kick-offs, rig-fitted ball physics, magnet-peg backlash, blur; no init push; no
# reward changes). Start: the ft_s2r12_lowlat_dynbp checkpoint chosen by the checkpoint sweep (SRC, START: required).
# Same hardware as s2r12 (1.2 m/s vector, 18.5 m/s^2, k = 15/s, CAN spike, delay 60/40, actuator lowlatF2 seed 0 =
# the default ACT), so no ramp. RUN = 1M env steps, checkpoints every 125k; exports dreamer_r2fts2r12b_<step>.pt.
# One GPU. Inside the allgpus container, from the code copy /opt/klask_s2r12n (s2r12b used START=5000000 and
# SRC=.../ft_s2r12_lowlat_dynbp/checkpoint_5000000.pt):
#   cd /opt/klask_s2r12n && GPU=<i> SRC=/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2/ft_s2r12_lowlat_dynbp/checkpoint_5000000.pt \
#     START=5000000 setsid nohup bash scripts/experiments/run_scripts/r2_ft_s2r12n_dynbp_run.sh > /dev/null 2>&1 &
# ("table condition everywhere", OFF by default: EXTRA="model.act_opponent_unknown=true model.imag_opponent_mask_p=1.0")
# 1. First launch only (no <logdir>/latest.pt and no init/COPY_DONE): copies SRC to <logdir>/init/ft_s2r12_start.pt
#    (cp to .part, byte-compare, rename) and checks that its step is START. SRC and its run are only read.
# 2. Waits until the GPU's used memory is below FREE_MIB, then trains. The trainer resumes from <logdir>/latest.pt (+ its
#    own saved replay buffer) whenever that exists, so a restart after a crash (up to MAX_RESTARTS) continues the run and
#    at the checkpoint step; the init copy is only used while no latest.pt exists.
# STATUS lines: $T/STATUS. Console: $T/$NAME.launch.log and <logdir>/console.log.
# Env: GPU, SRC, START (required), ACT, C (code copy), FREE_MIB, RUN, MAX_RESTARTS. For tests only: T, NAME,
# WANDB_MODE, EXTRA (more Hydra overrides), RESTART_SLEEP; DRY_RUN=1 prints the trainer command instead of running it
# (and copies nothing).
set -u
GPU=${GPU:?GPU index}
C=${C:-$(cd "$(dirname "$0")/../../.." && pwd)}
FREE_MIB=${FREE_MIB:-4000}
T=${T:-/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2}
NAME=${NAME:-ft_s2r12n_dynbp}
ACT=${ACT:-/workspace/klask_rl/logs/actuator_model/data/5bar_lowlatF2_20261028_encoder/checkpoints/model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon10_with_states_encoder_train_seed0.pt}  # lowlatF2 seed 0, as s2r12
SRC=${SRC:?SRC = the ft_s2r12_lowlat_dynbp checkpoint to start from (the choice of the checkpoint sweep)}
START=${START:?START = its step (verified)}  # the step counter continues from it
RUN=${RUN:-1000000}                 # fine-tune length: env.steps = START + RUN
MAX_RESTARTS=${MAX_RESTARTS:-3}
RESTART_SLEEP=${RESTART_SLEEP:-180}
WANDB_MODE=${WANDB_MODE:-online}
EXTRA=${EXTRA:-}
DRY_RUN=${DRY_RUN:-0}
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
D=$T/$NAME
INIT=$D/init/ft_s2r12_start.pt
END=$((START + RUN))
[ -f "$ACT" ] || { echo "actuator checkpoint $ACT missing" >&2; exit 1; }
BALLNET=$C/ball_model/frozen_models.pt  # the path written in config-sprite-r2-ft-s2r12n-dynbp.yaml (env.ball_physics.learned.path)
[ -f "$BALLNET" ] || { echo "learned ball model $BALLNET missing" >&2; exit 1; }
mkdir -p "$T"
status() { echo "$(date -u) $NAME: $*" >> "$T/STATUS"; }
cd "$C" || { echo "no code copy $C" >&2; exit 1; }
if [ "$DRY_RUN" != 1 ] && pgrep -f "train_dreamer.py.*logdir=$D( |$)" > /dev/null; then
  status "a trainer with logdir=$D is already running; not started"; exit 1
fi

# --- 1. The start checkpoint copy (first launch only) ---
if [ "$DRY_RUN" != 1 ] && [ ! -f "$D/latest.pt" ] && [ ! -f "$D/init/COPY_DONE" ]; then  # a dry run copies nothing
  case "$(readlink -f "$SRC")" in "$(readlink -f "$D")"/*) status "SRC lies inside the run's logdir; not started"; exit 1 ;; esac
  [ -f "$SRC" ] || { status "source $SRC missing; not started"; exit 1; }
  mkdir -p "$D/init"
  status "copying the start checkpoint $SRC -> $INIT (source only read)"
  cp "$SRC" "$INIT.part" && cmp -s "$SRC" "$INIT.part" || { status "copy of $SRC failed or differs; not started"; exit 1; }
  mv "$INIT.part" "$INIT"
  step=$(CUDA_VISIBLE_DEVICES="" PYTHONPATH=$C/source/klask_rl "$PY" scripts/dreamer/run_init.py --print-step "$INIT" 2>/dev/null | tail -1)
  if [ "$step" != "$START" ]; then status "the copy is at step '${step}', expected START=$START; not started"; exit 1; fi
  echo "$SRC -> $INIT: step $step, $(stat -c %s "$INIT") bytes, copied $(date -u)" > "$D/init/SOURCE"
  touch "$D/init/COPY_DONE"
  status "start checkpoint copied (step $step, byte-identical to the source)"
fi

# --- 2. Train (restart after a crash from the run's own latest.pt) ---
CMD=(env PYTHONPATH=$C/source/klask_rl WANDB_MODE=$WANDB_MODE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$PY" scripts/dreamer/train_dreamer.py --device cuda:$GPU --config-name=config-sprite-r2-ft-s2r12n-dynbp
  wandb_name=r2_pfsp_v2_$NAME logdir=$D device=cuda:$GPU sim_device=cuda:$GPU "train_devices=[cuda:$GPU]"
  micro_batch_size=10 env.steps=$END opponent_separation.enabled=true model.imag_opponent_recompute=true model.actor_grad=dynamics
  finetune_from.checkpoint=$INIT finetune_from.expect_step=$START finetune_from.source=$SRC
  env.actuator_model.checkpoint=$ACT)
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && CMD+=($EXTRA)
if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "${CMD[@]}"; exit 0; fi
tries=0
while true; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")" -lt "$FREE_MIB" ]; do sleep 60; done
  if [ -f "$D/latest.pt" ]; then how="resume from its own latest.pt + saved buffer"; else how="fine-tune start from $INIT (fresh buffer, fresh pool)"; fi
  status "starting on cuda:$GPU (try $tries; $how; code $(cat "$C/CODE_VERSION" 2>/dev/null); actuator $ACT; start $START, end $END)"
  "${CMD[@]}" >> "$T/$NAME.launch.log" 2>&1
  code=$?
  step=$(ls "$D"/checkpoint_*.pt 2>/dev/null | sed 's/.*checkpoint_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  status "exited (code $code, last checkpoint ${step:-none})"
  if [ "${step:-0}" -ge "$END" ]; then status "finished"; break; fi
  tries=$((tries + 1)); [ $tries -gt "$MAX_RESTARTS" ] && { status "giving up after $MAX_RESTARTS restarts"; break; }
  sleep "$RESTART_SLEEP"
done
