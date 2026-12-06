#!/bin/bash
# realft CPU test (inside the allgpus container): a tiny real+sim fine-tune on the CPU from a real checkpoint.
# PLUMBING CHECK ONLY: the default episodes include g28/g29 (the KL test set, never training data), hence
# realft.allow_excluded=true; the test's checkpoints are throwaway (under /tmp).
#   bash /opt/klask_realft_scratch/realft/cpu_test.sh
# Env: SRC (checkpoint), START (its step), EPISODES (realft episode dir), STEPS (env frames, default 160),
#      REALFT (1 = on, 0 = control without real rows), AMP (bfloat16 default: on the CPU the float16 GradScaler is
#      CUDA-only and disables itself, so float16 overflows go unchecked), LABEL, T (default /tmp/realft_cputest).
set -eu
C=$(cd "$(dirname "$0")/.." && pwd)
SRC=${SRC:-/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2/ft_s2r12b_dynbp/checkpoint_6000000.pt}
START=${START:-6000000}
EPISODES=${EPISODES:-/workspace/klask_rl/logs/realft/episodes/rig_20261030_g27_g29}
STEPS=${STEPS:-160}
REALFT=${REALFT:-1}
AMP=${AMP:-bfloat16}
LABEL=${LABEL:-realft${REALFT}_${AMP}}
T=${T:-/tmp/realft_cputest}
ACT=/workspace/klask_rl/logs/actuator_model/data/5bar_lowlatF2_20261028_encoder/checkpoints/model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon10_with_states_encoder_train_seed0.pt
D=$T/$(date +%Y%m%d_%H%M%S)_$LABEL
mkdir -p "$D/init"
cp "$SRC" "$D/init/start.pt.part" && cmp -s "$SRC" "$D/init/start.pt.part" && mv "$D/init/start.pt.part" "$D/init/start.pt"
RF=(realft.enable=false)
[ "$REALFT" = 1 ] && RF=(realft.enable=true realft.real_rows=2 realft.episodes_dir=$EPISODES realft.diag_windows=4 realft.allow_excluded=true)
cd "$C"
export CUDA_VISIBLE_DEVICES= PYTHONPATH=$C/source/klask_rl WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6
exec taskset -c 78-95 /workspace/isaaclab/_isaac_sim/python.sh realft/cpu_test_train_scratch.py "$D" \
  device=cpu sim_device=cpu "train_devices=[cpu]" wandb_name=realft_cputest \
  env.env_num=2 batch_size=2 micro_batch_size=2 batch_length=16 buffer.max_size=4000 model.amp_dtype=$AMP \
  model.compile=false trainer.video_pred_log=false trainer.train_ratio=1 trainer.update_log_every=32 \
  ++buffer.save_when_finished=false buffer.checkpoint_every=0 trainer.save_checkpoint_every=1000000000000 \
  env.steps=$((START + STEPS)) opponent_separation.enabled=true model.imag_opponent_recompute=true model.actor_grad=dynamics \
  ++finetune_from.checkpoint=$D/init/start.pt ++finetune_from.expect_step=$START ++finetune_from.source=$SRC model.loss_scales.smoothness=0.05 ++env.collision_avoidance.keepout_radius=0.035 \
  env.actuator_model.checkpoint=$ACT "${RF[@]}" \
  > "$D/console_stdout.log" 2>&1
