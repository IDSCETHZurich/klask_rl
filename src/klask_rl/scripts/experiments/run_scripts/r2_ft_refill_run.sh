#!/bin/bash
# Real-table fine-tune round K (realft, 2026-11-01; realft/FORMAT.md): the online fine-tune of ft_s2r12b_dynbp (same yaml: sim with the s2r12b
# sim-fidelity changes, corner kicks, smoothness 0, replay 50/40/10, self-play PFSP 100k, seed 0, same launcher logic)
# plus REAL_ROWS of every 40-row batch from fixed real-table episodes (EPISODES; never mirrored, opponent input 0).
# Run name ft_s2r12rt<K>_<TAG>; export name dreamer_r2fts2r12rt<K>_<TAG> (host: realft_export.sh).
# Inside the allgpus container, from this code copy (/opt/klask_realft):
#   cd /opt/klask_realft && GPU=<i> SRC=<checkpoint .pt> START=<its step> K=<round> TAG=<tag> \
#     EPISODES=/workspace/klask_rl/logs/realft/episodes/<dir>[:<dir>...] \
#     setsid nohup bash scripts/experiments/run_scripts/r2_realft_run.sh > /dev/null 2>&1 &
# Optional: RUN (env frames, default 100000 = ~1.3 h at s2r12b's speed), REAL_ROWS (default 10 = 25%; 20 = 50%),
# SAVE_EVERY (default 50000: checkpoints + realft diagnostics), LEARNED_BALL=1 (the s2r12n learned ball model in the
# sim), FREE_MIB, MAX_RESTARTS, EXTRA (more Hydra overrides), DRY_RUN=1 (print the trainer command; copies nothing).
# 1. First launch only: copies SRC to <logdir>/init/start.pt (cp .part, byte-compare, rename), checks its step = START.
# 2. Waits until the GPU's used memory is below FREE_MIB, then trains; restarts from <logdir>/latest.pt after a crash.
#    The replay buffer is never saved (buffer.checkpoint_every=0): ~60 GB per save, the disk is 98% full.
# STATUS lines: $T/STATUS. Console: $T/$NAME.launch.log and <logdir>/console.log (realft diagnostics lines).
set -u
# 2026-11-08 r2_ft_refill_run.sh (make_copy_ft_refill.py; refill2: update counter restarts after the refill): buffer SAVED (BUF_EVERY, default 1M, and at the end);
# REFILL transitions collected before updates (added to env.steps); RESTORE_POOL=1 restores the source's PFSP pool and
# score window (member files copied from SRC_POOL_DIR into <logdir>/pfsp on the first launch).
# 2026-11-07 (/opt/klask_realft_final only): CONFIG picks the yaml, default config-sprite-final-realft (final recipe + realft).
GPU=${GPU:?GPU index}
C=${C:-$(cd "$(dirname "$0")/../../.." && pwd)}
SRC=${SRC:?SRC = the start checkpoint (decided after the rig serve test; e.g. ft_s2r12b_dynbp/checkpoint_6000000.pt)}
START=${START:?START = its step (verified against the copy)}
K=${K:?K = round number (1, 2, 3)}
TAG=${TAG:?TAG = short tag, e.g. b6m}
EPISODES=${EPISODES:?EPISODES = realft episode dir(s), ':'-separated}
ALLOW_MANIFEST=${ALLOW_MANIFEST:?ALLOW_MANIFEST = the JSON list of curated files allowed to train}
RUN=${RUN:-100000}
REAL_ROWS=${REAL_ROWS:-10}
SAVE_EVERY=${SAVE_EVERY:-50000}
LEARNED_BALL=${LEARNED_BALL:-0}
FREE_MIB=${FREE_MIB:-4000}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RESTART_SLEEP=${RESTART_SLEEP:-180}
T=${T:-/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2}
NAME=${NAME:-ft_s2r12rt${K}_${TAG}}
ACT=${ACT:-/workspace/klask_rl/logs/actuator_model/data/5bar_lowlatF2_20261028_encoder/checkpoints/model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon10_with_states_encoder_train_seed0.pt}
WANDB_MODE=${WANDB_MODE:-online}
EXTRA=${EXTRA:-}
DRY_RUN=${DRY_RUN:-0}
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
D=$T/$NAME
INIT=$D/init/start.pt
REFILL=${REFILL:-0}; REFILL_END=${REFILL_END:-}; BUF_EVERY=${BUF_EVERY:-1000000}; RESTORE_POOL=${RESTORE_POOL:-0}; SRC_POOL_DIR=${SRC_POOL_DIR:-}
END=$((START + ${REFILL_END:-$REFILL} + RUN))  # 2026-11-09: stage A sets REFILL above REFILL_END (never trains)
[ -f "$ACT" ] || { echo "actuator checkpoint $ACT missing" >&2; exit 1; }
IFS=':' read -ra _dirs <<< "$EPISODES"
_n=0; for _d in "${_dirs[@]}"; do _n=$((_n + $(ls "$_d"/*.npz 2>/dev/null | wc -l))); done
[ "$_n" -gt 0 ] || { echo "no real episode files (*.npz) in $EPISODES" >&2; exit 1; }
mkdir -p "$T"
status() { echo "$(date -u) $NAME: $*" >> "$T/STATUS"; }
cd "$C" || { echo "no code copy $C" >&2; exit 1; }
if [ "$DRY_RUN" != 1 ] && pgrep -f "train_dreamer.py.*logdir=$D( |$)" > /dev/null; then
  status "a trainer with logdir=$D is already running; not started"; exit 1
fi

# --- 1. The start checkpoint copy (first launch only) ---
if [ "$DRY_RUN" != 1 ] && [ ! -f "$D/latest.pt" ] && [ ! -f "$D/init/COPY_DONE" ]; then
  case "$(readlink -f "$SRC")" in "$(readlink -f "$D")"/*) status "SRC lies inside the run's logdir; not started"; exit 1 ;; esac
  [ -f "$SRC" ] || { status "source $SRC missing; not started"; exit 1; }
  mkdir -p "$D/init"
  status "copying the start checkpoint $SRC -> $INIT (source only read)"
  cp "$SRC" "$INIT.part" && cmp -s "$SRC" "$INIT.part" || { status "copy of $SRC failed or differs; not started"; exit 1; }
  mv "$INIT.part" "$INIT"
  step=$(CUDA_VISIBLE_DEVICES="" PYTHONPATH=$C/source/klask_rl "$PY" scripts/dreamer/run_init.py --print-step "$INIT" 2>/dev/null | tail -1)
  if [ "$step" != "$START" ]; then status "the copy is at step '${step}', expected START=$START; not started"; exit 1; fi
  echo "$SRC -> $INIT: step $step, $(stat -c %Y "$INIT") mtime, copied $(date -u); episodes $EPISODES ($_n files)" > "$D/init/SOURCE"
  touch "$D/init/COPY_DONE"
  status "start checkpoint copied (step $step, byte-identical to the source)"
fi

if [ "${SIM_ONLY:-0}" = 1 ]; then REALFT_ARGS="realft.enable=false"; else REALFT_ARGS="realft.enable=true realft.episodes_dir=$EPISODES realft.allow_manifest=$ALLOW_MANIFEST realft.real_rows=$REAL_ROWS"; fi
# 2026-11-08: PFSP pool member files of the source (only those in the start checkpoint's pfsp_state) -> <logdir>/pfsp
if [ "$DRY_RUN" != 1 ] && [ "$RESTORE_POOL" = 1 ] && [ ! -f "$D/pfsp/POOL_COPIED" ]; then
  [ -d "$SRC_POOL_DIR" ] || { status "RESTORE_POOL=1 but SRC_POOL_DIR '$SRC_POOL_DIR' missing; not started"; exit 1; }
  mkdir -p "$D/pfsp"
  files=$(CUDA_VISIBLE_DEVICES="" "$PY" -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(' '.join(m['file'] for m in c['pfsp_state']['pool']['members']))" "$INIT" 2>/dev/null | tail -1)
  [ -n "$files" ] || { status "no pfsp_state members in $INIT; not started"; exit 1; }
  for f in $files; do cp -p "$SRC_POOL_DIR/$f" "$D/pfsp/$f" || { status "pool member $f missing in $SRC_POOL_DIR; not started"; exit 1; }; done
  echo "$files" > "$D/pfsp/POOL_COPIED"; status "PFSP pool copied ($(echo $files | wc -w) members from $SRC_POOL_DIR)"
fi
# --- 2. Train (restart after a crash from the run's own latest.pt) ---
CMD=(env PYTHONPATH=$C/source/klask_rl WANDB_MODE=$WANDB_MODE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$PY" scripts/dreamer/train_dreamer.py --device cuda:$GPU --config-name=${CONFIG:-config-sprite-final-realft}
  wandb_name=r2_pfsp_v2_$NAME logdir=$D device=cuda:$GPU sim_device=cuda:$GPU "train_devices=[cuda:$GPU]"
  micro_batch_size=10 env.steps=$END opponent_separation.enabled=true model.imag_opponent_recompute=true model.actor_grad=dynamics
  finetune_from.checkpoint=$INIT finetune_from.expect_step=$START finetune_from.source=$SRC
  env.actuator_model.checkpoint=$ACT
  $REALFT_ARGS trainer.save_checkpoint_every=$SAVE_EVERY
  buffer.checkpoint_every=$BUF_EVERY ++buffer.save_when_finished=true ++trainer.refill_steps=$REFILL $([ -n "${BUFFER_FROM:-}" ] && echo ++finetune_from.buffer_from=$BUFFER_FROM)
  ++finetune_from.restore_pool=$([ "$RESTORE_POOL" = 1 ] && echo true || echo false) ++finetune_from.restore_scores=$([ "$RESTORE_POOL" = 1 ] && echo true || echo false))  # never save the ~60 GB replay buffer (disk); a crash restart resumes without it
if [ "$LEARNED_BALL" = 1 ]; then
  [ -f "$C/ball_model/frozen_models.pt" ] || { echo "learned ball model $C/ball_model/frozen_models.pt missing" >&2; exit 1; }
  CMD+=(+env.ball_physics.learned.enable=true +env.ball_physics.learned.path=$C/ball_model/frozen_models.pt
        +env.ball_physics.learned.use_model_physics=true)
fi
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && CMD+=($EXTRA)
if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "${CMD[@]}"; exit 0; fi
tries=0
while true; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")" -lt "$FREE_MIB" ]; do sleep 60; done
  if [ -f "$D/latest.pt" ]; then how="resume from its own latest.pt + saved buffer"; else how="fine-tune start from $INIT (fresh buffer, fresh pool)"; fi
  status "starting on cuda:$GPU (try $tries; $how; code $(head -1 "$C/CODE_VERSION" 2>/dev/null); real $EPISODES, $REAL_ROWS rows/batch; start $START, end $END)"
  "${CMD[@]}" >> "$T/$NAME.launch.log" 2>&1
  code=$?
  step=$(ls "$D"/checkpoint_*.pt 2>/dev/null | sed 's/.*checkpoint_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  status "exited (code $code, last checkpoint ${step:-none})"
  if [ "${step:-0}" -ge "$END" ]; then status "finished; export on the host: realft_export.sh $K $TAG"; break; fi
  tries=$((tries + 1)); [ $tries -gt "$MAX_RESTARTS" ] && { status "giving up after $MAX_RESTARTS restarts"; break; }
  sleep "$RESTART_SLEEP"
done
