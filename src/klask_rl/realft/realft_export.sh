#!/bin/bash
# realft (2026-11-01): export a real-table fine-tune checkpoint for the rig, with the same exporter and checks as the
# ft_s2r12b_dynbp exports: $W/
# dreamer_r2fts2r12rt<K>_<TAG>.pt + _config.json (rssm.opponent_latent removed; envelope keys velocity_limits vector,
# max_velocity 1.2, max_acceleration 18.5, step_dt 0.02, max_dv_per_step 0.37 checked; image policy, 2-D actor).
# HOST script (docker exec into the allgpus container; exporter from /opt/klask_realft). Never overwrites.
#   W=<weights dir> bash realft_export.sh <K> <TAG> [STEP]     (default STEP: the run's last checkpoint; another STEP gets _<step>)
set -u
K=${1:?round}; TAG=${2:?tag}; STEP=${3:-}
C=isaac-lab-klask-rl_allgpus; NAME=ft_s2r12rt${K}_${TAG}
D=/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2/$NAME
HOST_LOGS=${HOST_LOGS:-$(cd "$(dirname "$0")/.." && pwd)/logs}; W=${W:?set W to the folder for the exported weights}
last=$(docker exec $C bash -c "ls $D/checkpoint_*.pt 2>/dev/null" | sed 's/.*checkpoint_\([0-9]*\).pt/\1/' | sort -n | tail -1)
[ -n "$last" ] || { echo "no checkpoints in $D" >&2; exit 1; }
step=${STEP:-$last}
out=$W/dreamer_r2fts2r12rt${K}_${TAG}; [ "$step" = "$last" ] || out=${out}_$step
[ -e $out.pt ] && { echo "$out.pt exists; not overwriting" >&2; exit 1; }
O=/workspace/klask_rl/logs/experiments/realft_export/$NAME/$step
docker exec -e CUDA_VISIBLE_DEVICES= $C bash -c "cd /opt/klask_realft && mkdir -p $O && taskset -c 80-83 \
  /workspace/isaaclab/_isaac_sim/python.sh scripts/dreamer/export_dreamer_checkpoint.py --checkpoint $D/checkpoint_$step.pt \
  --config $D/.hydra/config.yaml --output-dir $O" > /dev/null 2>&1
src=$HOST_LOGS/experiments/realft_export/$NAME/$step/checkpoint_${step}_inference
[ -s $src.pt ] && [ -s ${src}_config.json ] || { echo "export failed (no output in $O)" >&2; exit 1; }
python3 - ${src}_config.json ${src}_checked_config.json <<'EOF' || { echo "config check FAILED; not exported" >&2; exit 1; }
import json, sys
d = json.load(open(sys.argv[1]))
latent = d.get("rssm", {}).pop("opponent_latent", None)
assert not (latent or {}).get("enabled", False), latent
want = {"velocity_limits": "vector", "max_velocity": 1.2, "max_acceleration": 18.5, "step_dt": 0.02, "max_dv_per_step": 0.37}
bad = {k: d.get(k) for k, v in want.items() if not (d.get(k) == v or (isinstance(v, float) and abs(float(d.get(k) or -1) - v) < 1e-9))}
assert not bad, f"envelope keys differ: {bad}"
assert d["actor"].get("shape") == [2] and d.get("obs_mode") == "image", (d["actor"].get("shape"), d.get("obs_mode"))
json.dump(d, open(sys.argv[2], "w"), indent=2)
EOF
cp ${src}_checked_config.json ${out}_config.json && cp $src.pt $out.tmp.pt && mv $out.tmp.pt $out.pt
echo "$(basename $out).pt: exported $(date '+%F %H:%M') from klask_rl logs/dreamer/training/r2_pfsp_v2/$NAME/checkpoint_$step.pt
  (realft round $K, tag $TAG: real-table fine-tune, export script from /opt/klask_realft); same envelope as s2r12b (velocity_limits
  vector, max_velocity 1.2, max_acceleration 18.5, step_dt 0.02, max_dv_per_step 0.37); _config.json minus rssm.opponent_latent.
  Rig profile: s2r12." >> $W/README.txt
echo "exported $out.pt (+ _config.json) from $D/checkpoint_$step.pt"
