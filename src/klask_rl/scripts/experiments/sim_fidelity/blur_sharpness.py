"""Sharpness of sim policy images vs the rig's, with and without the blur augmentation (no Isaac; 2026-10-30).

Sharpness = variance of the 3x3 Laplacian of the grey image (cv2.Laplacian, CV_64F), on the 126x96 board image the
policy sees (also on the zero-padded 128x128 tensor, which is what the rig session's "~3700 sim" number used).
Sim: the sprite renderer with the s2r12 look (new background, the colour augmentation), random peg/ball positions,
a random colour variant and each blur level. Rig: the policy images of game g27 (dreamer_r2fts2r12_7375000).

    python3 scripts/experiments/sim_fidelity/blur_sharpness.py --levels 0 0.4 0.6 0.8 1.0
"""

import argparse
import importlib.util
import os
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RIG = os.environ.get("KLASK_RIG_NPZ", "g27_policy_steps.npz")  # recorded rig game (image_bgr)
AUG = {  # config-sprite-r2-ft-s2r12-lowlat-dynbp.yaml env.augmentation
    "hold_per_episode": True,
    "brightness": {"enabled": True, "range": [0.9, 1.1], "levels": 3},
    "contrast": {"enabled": True, "range": [0.85, 1.15], "levels": 3},
    "gamma": {"enabled": True, "range": [0.8, 1.2], "levels": 3},
    "color_temp": {"enabled": True, "range": [-0.125, 0.125], "levels": 3},
    "saturation": {"enabled": True, "range": [0.7, 1.3], "levels": 3},
    "hue": {"enabled": True, "range": [-5, 5], "levels": 3},
}


def lap_var(bgr):
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def pad128(img_hw3):
    out = np.zeros((128, 128, 3), np.uint8)
    out[: img_hw3.shape[0], : img_hw3.shape[1]] = img_hw3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.4, 0.6, 0.8, 1.0, 1.2])
    ap.add_argument("--frames", type=int, default=400, help="sim frames per level")
    ap.add_argument("--background", default="board_full_median_20261028.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("board_renderer", ROOT / "dreamer/sprite_renderer/board_renderer.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    assets = ROOT / "dreamer/sprite_renderer/assets"
    r = br.BoardRenderer(str(assets / "sprites"), str(assets / "background" / args.background), output_size=(96, 126),
                         target_frame="sim", augmentation_cfg=AUG)
    g = np.random.default_rng(args.seed)
    print(f"renderer: {r.num_variants} colour variants")

    rig = np.load(RIG)["image_bgr"]  # (T, 96, 126, 3) landscape (rig orientation)
    rig_v = np.array([lap_var(rig[i]) for i in range(0, len(rig), 4)])
    rig_p = np.array([lap_var(pad128(np.ascontiguousarray(np.rot90(rig[i])))) for i in range(0, len(rig), 4)])
    q = lambda a: f"median {np.median(a):6.0f}  IQR {np.percentile(a, 25):6.0f}-{np.percentile(a, 75):6.0f}  p10-p90 {np.percentile(a, 10):6.0f}-{np.percentile(a, 90):6.0f}"
    print(f"rig g27 ({len(rig_v)} frames)   126x96: {q(rig_v)} | 128 padded: {q(rig_p)}")
    states = []
    for _ in range(args.frames):
        p1 = (g.uniform(-0.14, 0.14), g.uniform(-0.19, -0.04))
        p2 = (g.uniform(-0.14, 0.14), g.uniform(0.04, 0.19))
        b = (g.uniform(-0.15, 0.15), g.uniform(-0.2, 0.2))
        states.append((p1, p2, b, int(g.integers(0, r.num_variants))))
    res = {}
    for s in args.levels:
        v, vp = [], []
        for p1, p2, b, aug in states:
            img = r.render(p1, p2, b, aug_id=aug, blur_sigma=s)
            v.append(lap_var(img))
            vp.append(lap_var(pad128(img)))
        res[s] = (np.array(v), np.array(vp))
        print(f"sim sigma {s:4.2f} px            126x96: {q(res[s][0])} | 128 padded: {q(res[s][1])}")
    allv = np.concatenate([res[s][0] for s in args.levels])
    allp = np.concatenate([res[s][1] for s in args.levels])
    print(f"sim, levels {args.levels} uniform: 126x96: {q(allv)} | 128 padded: {q(allp)}")
    print(f"share of sim frames inside the rig's p10-p90 (126x96): "
          f"{np.mean((allv >= np.percentile(rig_v, 10)) & (allv <= np.percentile(rig_v, 90))):.0%}; below the rig's p10 "
          f"{np.mean(allv < np.percentile(rig_v, 10)):.0%}, above its p90 {np.mean(allv > np.percentile(rig_v, 90)):.0%}")


if __name__ == "__main__":
    main()
