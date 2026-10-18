#!/bin/bash
# Record and render self-play games of the 5-bar fine-tune (tournament/configs/watch_ft_5bar_dynbp_selfplay.yaml) for
# watching. Inside the allgpus container, from a code copy of this branch (logs/ = a link to /workspace/klask_rl/logs):
#   GPU=3 bash scripts/experiments/run_scripts/watch_ft_5bar_dynbp.sh
# The tournament tool runs from THIS code copy (PYTHONPATH=<copy>/source/klask_rl, project root = the copy; do not pass
# --project-root /workspace/klask_rl: that imports the main checkout's older code). A wall-clock limit (WALL s, default
# 3600) stops a recording that hangs; whatever games finished are rendered anyway (MP4 per game + all_games.mp4).
# Env: GPU (required), C (code copy), CONFIG, NAME (output name), WALL, CKPT (other checkpoint of the run, optional).
set -u
GPU=${GPU:?GPU index}
C=${C:-$(cd "$(dirname "$0")/../../.." && pwd)}
CONFIG=${CONFIG:-scripts/tournament/configs/watch_ft_5bar_dynbp_selfplay.yaml}
NAME=${NAME:-watch_ft_5bar_dynbp_selfplay}
WALL=${WALL:-3600}
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
OUT=logs/experiments/watch/$NAME
cd "$C" || { echo "no code copy $C" >&2; exit 1; }
[ -e "$OUT" ] && { echo "$C/$OUT exists; pick another NAME=..." >&2; exit 1; }
if [ -n "${CKPT:-}" ]; then  # e.g. CKPT=checkpoint_2250000.pt: a copy of the config pointing at that checkpoint
  sed "s#ft_5bar_dynbp/checkpoint_2500000.pt#ft_5bar_dynbp/$CKPT#" "$CONFIG" > "/tmp/$NAME.yaml"
  CONFIG=/tmp/$NAME.yaml
fi
PYTHONPATH=$C/source/klask_rl timeout --signal=INT "$WALL" "$PY" scripts/tournament/run_tournament.py \
  --config "$CONFIG" --device "cuda:$GPU" --output "$OUT" > "$OUT.log" 2>&1
echo "tournament exit $? (124 = stopped by the wall-clock limit)"
pkill -f "worker.py --manifest $C/$OUT/" 2>/dev/null; pkill -f "worker.py --manifest .*/$OUT/" 2>/dev/null
ls "$OUT"/*_leg*/states 2>/dev/null
PYTHONPATH=$C/source/klask_rl nice -n 10 "$PY" scripts/experiments/render_recorded_games.py --match_dir "$OUT" \
  --output "logs/experiments/watch/videos_${NAME#watch_}" 2>&1 | grep -E "^game|wrote|Error|Traceback"
