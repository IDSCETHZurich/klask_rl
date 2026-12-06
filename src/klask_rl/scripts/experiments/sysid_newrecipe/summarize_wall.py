"""Summary of env_checks.py wall rows (npz wall_rows: trial, env, side, v0, stop, face, behind_hole, v_in, v_out,
min_peg_dist): per end wall and start speed, the median ball-centre stop, face, stop behind the hole centre and the
normal speed kept. Rows with a peg within 20 mm or a ball that did not reach y > 0.19 are dropped.
    python summarize_wall.py A.npz [B.npz ...]"""
import json
import sys

import numpy as np

for p in sys.argv[1:]:
    d = np.load(p)["wall_rows"]
    out = {}
    keep = (d[:, 9] > 0.02) & (d[:, 2] * 0 + d[:, 4] > 0.19)
    for side, name in ((1.0, "+y wall"), (-1.0, "-y wall")):
        rows = {}
        for v in (0.15, 0.3, 0.6, 1.0):
            m = keep & (d[:, 2] == side) & (np.abs(d[:, 3] - v) < 1e-3)
            if not m.any():
                continue
            rows[f"{v} m/s"] = {"n": int(m.sum()), "stop_mm": round(1000 * float(np.median(d[m, 4])), 2),
                                "face_mm": round(1000 * float(np.median(d[m, 5])), 2),
                                "behind_hole_mm": round(1000 * float(np.median(d[m, 6])), 2),
                                "normal_kept": round(float(np.median(d[m, 8] / d[m, 7])), 3),
                                "bounced_back": int((d[m, 8] > 0.02).sum())}
        out[name] = rows
    print(p)
    print(json.dumps(out, indent=1))
