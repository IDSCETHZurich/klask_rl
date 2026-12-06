#!/bin/bash
# KLASK R2 vs DreamerV3 seed study (config-sprite-klask-r2-vs-v3-study.yaml): all runs on ONE GPU, one
# after another, inside the allgpus container from a code copy:
#   GPU=<i> ACT=<actuator checkpoint> setsid nohup bash scripts/experiments/run_scripts/r2_vs_v3_study_run.sh > /dev/null 2>&1 &
# Arms (only these differ): r2 = model.rep_loss r2dreamer (+ the detached video decoder, no effect on learning);
# v3 = model.rep_loss dreamer. Micro-batch per arm for memory only (the batch is the same).
# ORDER (default "r2:0 v3:0 r2:1 v3:1 r2:2 v3:2", interleaved so complete pairs exist early) lists arm:seed jobs; a job
# whose last checkpoint reached STEPS is skipped, so restarting this script continues the queue.
# Resume rule (only weights + the full buffer at the same step count as a continuation): after an exit below STEPS the
# job resumes from latest.pt only if the trainer wrote its buffer after latest.pt (stop or Python crash: the trainer
# saves both in its finally block); otherwise (hard kill) the folder moves to $T/_failed/ and the job restarts from
# scratch. After MAX_RESTARTS the queue moves to the next job. A CUDA OOM exit retries with model.compile_mode=default. Finished buffers are compressed losslessly.
# STATUS lines: $T/STATUS. Console: $T/<arm>_s<seed>.launch.log and <logdir>/console.log.
# Env: GPU, ACT (required); C (code copy), ORDER, STEPS, FREE_MIB, MAX_RESTARTS (per job), WANDB_MODE, EXTRA (more
# Hydra overrides, all jobs), T, DRY_RUN=1 (print the commands only).
set -u
GPU=${GPU:?GPU index}
ACT=${ACT:?actuator network checkpoint}
C=${C:-$(cd "$(dirname "$0")/../../.." && pwd)}
ORDER=${ORDER:-r2:0 v3:0 r2:1 v3:1 r2:2 v3:2}
STEPS=${STEPS:-500000}
FREE_MIB=${FREE_MIB:-4000}
MAX_RESTARTS=${MAX_RESTARTS:-3}
RESTART_SLEEP=${RESTART_SLEEP:-120}
WANDB_MODE=${WANDB_MODE:-online}
EXTRA=${EXTRA:-}
DRY_RUN=${DRY_RUN:-0}
T=${T:-/workspace/klask_rl/logs/dreamer/training/r2_vs_v3_5bar}
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
COMPRESS=${COMPRESS:-/opt/buffer_tools/compress_buffer.py}
[ -f "$ACT" ] || { echo "actuator checkpoint $ACT missing" >&2; exit 1; }
cd "$C" || { echo "no code copy $C" >&2; exit 1; }
[ "$DRY_RUN" = 1 ] || mkdir -p "$T"
status() { [ "$DRY_RUN" = 1 ] && echo "STATUS: $*" || echo "$(date -u) $*" >> "$T/STATUS"; }
last_ckpt() { ls "$1"/checkpoint_*.pt 2>/dev/null | sed 's/.*checkpoint_\([0-9]*\).pt/\1/' | sort -n | tail -1; }

for job in $ORDER; do
  arm=${job%%:*}; seed=${job##*:}; NAME=${arm}_s$seed; D=$T/$NAME
  case $arm in
    r2) ARM_ARGS=(model.rep_loss=r2dreamer model.viz_decoder=true micro_batch_size=10) ;;
    v3) ARM_ARGS=(model.rep_loss=dreamer model.viz_decoder=false micro_batch_size=5) ;;
    *) echo "unknown arm $arm" >&2; exit 1 ;;
  esac
  step=$(last_ckpt "$D")
  if [ "${step:-0}" -ge "$STEPS" ]; then status "$NAME: already finished (checkpoint $step); skipped"; continue; fi
  if [ "$DRY_RUN" != 1 ] && pgrep -f "train_dreamer.py.*logdir=$D( |$)" > /dev/null; then
    status "$NAME: a trainer with logdir=$D is already running; queue stopped"; exit 1
  fi
  CMD=(env PYTHONPATH=$C/source/klask_rl WANDB_MODE=$WANDB_MODE PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    "$PY" scripts/dreamer/train_dreamer.py --device cuda:$GPU --config-name=config-sprite-klask-r2-vs-v3-study
    wandb_name=r2_vs_v3_$NAME logdir=$D seed=$seed device=cuda:$GPU sim_device=cuda:$GPU "train_devices=[cuda:$GPU]"
    env.steps=$STEPS env.actuator_model.checkpoint=$ACT "${ARM_ARGS[@]}")
  # shellcheck disable=SC2206
  [ -n "$EXTRA" ] && CMD+=($EXTRA)
  if [ "$DRY_RUN" = 1 ]; then echo "== $NAME"; printf '%s\n' "${CMD[@]}"; continue; fi
  tries=0; oom_args=()
  while true; do
    until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")" -lt "$FREE_MIB" ]; do sleep 60; done
    if [ -f "$D/latest.pt" ]; then how="resume from latest.pt + saved buffer"; else how="from scratch"; fi
    status "$NAME: starting on cuda:$GPU (try $tries; $how; actuator $ACT; code $(cat "$C/CODE_VERSION" 2>/dev/null); end $STEPS ${oom_args[*]})"
    "${CMD[@]}" "${oom_args[@]}" >> "$T/$NAME.launch.log" 2>&1
    code=$?
    step=$(last_ckpt "$D")
    status "$NAME: exited (code $code, last checkpoint ${step:-none})"
    if [ "${step:-0}" -ge "$STEPS" ]; then
      status "$NAME: finished"
      if [ -d "$D/replay_buffer" ]; then
        (env PYTHONPATH=/opt/buffer_tools/py nice -n 15 taskset -c 96-111 "$PY" "$COMPRESS" compress --threads 16 \
          "$D/replay_buffer" > "$T/$NAME.compress.log" 2>&1 && status "$NAME: buffer compressed losslessly") &
      fi
      break
    fi
    tries=$((tries + 1))
    if [ $tries -gt "$MAX_RESTARTS" ]; then status "$NAME: giving up after $MAX_RESTARTS restarts; next job"; break; fi
    if grep -qE "CUDA out of memory|OutOfMemoryError" "$D/console.log" 2>/dev/null && [ ${#oom_args[@]} -eq 0 ]; then
      oom_args=(model.compile_mode=default); status "$NAME: CUDA OOM; retrying with model.compile_mode=default"
    fi
    if [ -d "$D" ] && ! { [ -f "$D/latest.pt" ] && [ "$D/replay_buffer.latest" -nt "$D/latest.pt" ]; }; then
      mkdir -p "$T/_failed"; mv "$D" "$T/_failed/${NAME}_$(date -u +%Y%m%d_%H%M%S)"
      status "$NAME: no buffer saved after latest.pt (hard kill or no checkpoint) -> folder moved to _failed/, restarting from scratch"
    fi
    sleep "$RESTART_SLEEP"
  done
done
status "queue done ($ORDER)"
