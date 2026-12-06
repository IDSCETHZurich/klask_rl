"""Sys-ID Level 1 (2026-10-30): cut the real ball tracks into free-motion segments (rules fixed
before any analysis). Host numpy only.

Rules (design) and the implementation details chosen on the 21 FIT bags only (before any held-out result):
  - free ball motion between peg contacts; a segment starts >= 50 ms after the last peg contact and ends at the next
    peg contact, a detection gap > 30 ms, the ball entering a goal, or 1.5 s; kept if >= 0.2 s long with a start speed
    >= 0.1 m/s; wall bounces stay inside;
  - peg contact: ball centre within CONTACT_R = 30 mm of a peg: the robot's magnet (encoder FK at the ball stamp + 8 ms,
    the rig's alignment) and both camera-tracker pegs (/board_state, led by 40 ms x their velocity: the tracker runs
    36-46 ms behind the encoders). The geometric contact distance is ~15 mm (ball 7 + peg ~8); 30 mm covers the
    magnet-peg slack (4 mm), the tracker lag and 110 Hz sampling. On the fit bags, 90 % of the ball's speed-ups had a
    peg within 29 mm;
  - also treated as contacts (things the peg positions cannot show: hands, a missed peg, false detections):
      * a speed-up: the 5-sample line-fit speed after a sample exceeds the one before by > 0.3 m/s, with the ball
        > 20 mm from every wall (a free ball only slows down; at walls the fits straddle the bounce);
      * a detection jump: consecutive detections implying > 4 m/s (a false blob; the next sample also breaks);
    and a detection gap (> 30 ms) both ends a segment and counts as a contact for the next start;
  - goal: ball centre within 30 mm of a goal-hole centre (/board_state goal positions), or the tracker's
    ball-in-goal flag;
  - one segment per free stretch (the first 1.5 s); start state: a straight-line fit to the first 5 samples (position
    at the first sample's time, velocity = slope), which must lie within 60 ms.
Frame: the tracks are in the image frame (x 0..0.42 along the table from the robot's back wall, y 0..0.32). They are
mapped per axis onto the sim's ball-centre limits (sim walls at x +-0.16, y -0.2089 / +0.2151, ball radius 7 mm) from
the real ball-centre limits measured on the fit bags (bounce apexes: intersection of straight-line fits before and after
the bounce): sim_y = -0.2019 + (img_x - X0) * k_y, sim_x = -0.153 + (img_y - Y0) * k_x (the board is mirror symmetric
in sim x, so the sign does not matter).

    python3 segment.py <out_dir>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("KLASK_SYSID_TRACKS", "klask_sysid_ball_tracks"))  # ball tracks: tracks/*.npz + split.json
TRACKS = DATA / "tracks"
SPLIT = DATA / "split.json"
PEGS = Path(__file__).resolve().parents[3] / "logs/experiments/sysid_level1/pegs"

CONTACT_R = 0.030
ENC_SHIFT = 0.008
CAM_LEAD = 0.040
START_AFTER = 0.050
GAP = 0.030
MAX_LEN = 1.5
MIN_LEN = 0.2
MIN_SPEED = 0.1
SPEEDUP = 0.3
SPEEDUP_WALL = 0.020
JUMP_SPEED = 4.0
GOAL_R = 0.030
# sim ball-centre limits (scripts/experiments/sim_fidelity/ball_physics_test.py wall faces minus the 7 mm radius)
SIM_X = (-0.153, 0.153)
SIM_Y = (-0.2019, 0.2081)


def load_track(name):
    d = np.load(TRACKS / f"{name}.npz")
    t, x, y = d["t"], d["x"], d["y"]
    if len(t) == 0:
        return t, x, y
    keep = np.r_[True, np.diff(t) > 1e-4]
    return t[keep], x[keep], y[keep]


def wall_limits(names):
    """Real ball-centre limits (image frame) from bounce apexes on the given bags: {(axis, side): value}."""
    res = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    for name in names:
        t, x, y = load_track(name)
        if len(t) < 20:
            continue
        P = np.c_[x, y]
        for ax, lim in ((0, 0.42), (1, 0.32)):
            c = P[:, ax]
            for k in range(4, len(t) - 4):
                if t[k + 4] - t[k - 4] > 0.08:
                    continue
                for side in (0, 1):
                    near = c[k] < 0.02 if side == 0 else c[k] > lim - 0.02
                    if not near:
                        continue
                    ext = (c[k] <= c[k - 1] and c[k] < c[k + 1]) if side == 0 else (c[k] >= c[k - 1] and c[k] > c[k + 1])
                    if not ext:
                        continue
                    pb = np.polyfit(t[k - 4:k] - t[k], c[k - 4:k], 1)
                    pa = np.polyfit(t[k + 1:k + 5] - t[k], c[k + 1:k + 5], 1)
                    vb, va = pb[0], pa[0]
                    if (side == 0 and not (vb < -0.15 and va > 0.05)) or (side == 1 and not (vb > 0.15 and va < -0.05)):
                        continue
                    tc = (pa[1] - pb[1]) / (pb[0] - pa[0])
                    if abs(tc) > 0.012:
                        continue
                    res[(ax, side)].append(pb[1] + pb[0] * tc)
    return {k: float(np.median(v)) for k, v in res.items()}, {f"{k}": len(v) for k, v in res.items()}


def make_mapping(lim):
    ky = (SIM_Y[1] - SIM_Y[0]) / (lim[(0, 1)] - lim[(0, 0)])
    kx = (SIM_X[1] - SIM_X[0]) / (lim[(1, 1)] - lim[(1, 0)])
    return {"x0": lim[(0, 0)], "y0": lim[(1, 0)], "ky": ky, "kx": kx}


def to_sim(m, x_img, y_img):
    """image frame -> sim frame (sim x, sim y)"""
    sy = SIM_Y[0] + (x_img - m["x0"]) * m["ky"]
    sx = SIM_X[0] + (y_img - m["y0"]) * m["kx"]
    return sx, sy


def _interp(ts, vals, t, maxgap):
    out = np.full((len(t), vals.shape[1]), np.nan)
    if len(ts) < 2:
        return out
    for j in range(vals.shape[1]):
        out[:, j] = np.interp(t, ts, vals[:, j])
    i = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    dd = np.minimum(np.abs(ts[i] - t), np.abs(ts[i - 1] - t))
    out[dd > maxgap] = np.nan
    return out


def line_fit(t, p):
    tt = t - t[0]
    A = np.c_[np.ones_like(tt), tt]
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    return coef[0], coef[1]  # position at t[0], velocity


def segment_bag(name, mapping, stats):
    bag = name.replace("extra_", "")
    t, x, y = load_track(name)
    n = len(t)
    if n < 10:
        return []
    pg = np.load(PEGS / f"{bag}.npz")
    b, e = pg["board"], pg["enc"]
    L = _interp(b[:, 0], b[:, 2:6], t, 0.03)
    R = _interp(b[:, 0], b[:, 6:10], t, 0.03)
    E = _interp(e[:, 0], e[:, 1:3], t + ENC_SHIFT, 0.03) if len(e) > 1 else np.full((n, 2), np.nan)
    status = _interp(b[:, 0], b[:, 1:2], t, 0.03)[:, 0]
    # contacts
    dl = np.hypot(x - (L[:, 0] + CAM_LEAD * L[:, 2]), y - (L[:, 1] + CAM_LEAD * L[:, 3]))
    dr = np.hypot(x - (R[:, 0] + CAM_LEAD * R[:, 2]), y - (R[:, 1] + CAM_LEAD * R[:, 3]))
    de = np.hypot(x - E[:, 0], y - E[:, 1])
    contact = np.fmin(np.fmin(dl, dr), de) < CONTACT_R
    # goals
    goal = (np.hypot(x - 0.0341, y - 0.1589) < GOAL_R) | (np.hypot(x - 0.3856, y - 0.1592) < GOAL_R)
    st = np.nan_to_num(status, nan=0).astype(np.int64)
    goal |= ((st & 2) > 0) | ((st & 4) > 0)
    # gaps and jumps: break[k] = no continuity between sample k-1 and k
    dt = np.diff(t)
    step = np.hypot(np.diff(x), np.diff(y))
    brk = np.zeros(n, bool)
    brk[1:] = (dt > GAP) | (step / np.maximum(dt, 1e-4) > JUMP_SPEED)
    jump_bad = np.zeros(n, bool)
    jb = np.where(step / np.maximum(dt, 1e-4) > JUMP_SPEED)[0]
    jump_bad[jb + 1] = True
    if len(jb):
        brk[np.minimum(jb + 2, n - 1)] = True
    # speed-ups away from walls (sim-frame distances to the mapped walls)
    sx, sy = to_sim(mapping, x, y)
    dwall = np.minimum.reduce([sx - SIM_X[0], SIM_X[1] - sx, sy - SIM_Y[0], SIM_Y[1] - sy])
    speedup = np.zeros(n, bool)
    for k in range(5, n - 5):
        if t[k + 4] - t[k - 5] > 0.10 or brk[k - 4:k + 5].any():
            continue
        _, vb = line_fit(t[k - 5:k], np.c_[sx[k - 5:k], sy[k - 5:k]])
        _, va = line_fit(t[k:k + 5], np.c_[sx[k:k + 5], sy[k:k + 5]])
        if np.hypot(*va) - np.hypot(*vb) > SPEEDUP and dwall[k] > SPEEDUP_WALL:
            speedup[k] = True
    blocker = contact | speedup | jump_bad | goal
    segs = []
    k = 0
    last_block = -np.inf
    while k < n:
        if blocker[k] or brk[k]:
            last_block = t[k]
            k += 1
            continue
        if t[k] < last_block + START_AFTER:
            k += 1
            continue
        # candidate start k: the first 5 samples clean and within 60 ms
        if k + 5 > n or t[k + 4] - t[k] > 0.06 or blocker[k:k + 5].any() or brk[k + 1:k + 5].any():
            k += 1
            continue
        end = k
        while end + 1 < n and not blocker[end + 1] and not brk[end + 1] and t[end + 1] - t[k] <= MAX_LEN:
            end += 1
        if end + 1 >= n:
            reason = "bag end"
        elif t[end + 1] - t[k] > MAX_LEN:
            reason = "1.5 s"
        elif goal[end + 1]:
            reason = "goal"
        elif contact[end + 1]:
            reason = "peg contact"
        elif speedup[end + 1]:
            reason = "speed-up"
        else:
            reason = "gap/jump"
        tt = t[k:end + 1] - t[k]
        P = np.c_[sx[k:end + 1], sy[k:end + 1]]
        p0, v0 = line_fit(t[k:k + 5], P[:5])
        dur = tt[-1]
        sp0 = float(np.hypot(*v0))
        stats["candidates"] += 1
        if dur < MIN_LEN:
            stats["short"] += 1
        elif sp0 < MIN_SPEED:
            stats["slow"] += 1
        else:
            dw = np.minimum.reduce([P[:, 0] - SIM_X[0], SIM_X[1] - P[:, 0], P[:, 1] - SIM_Y[0], SIM_Y[1] - P[:, 1]])
            wall_i = np.where(dw < 0.004)[0]
            segs.append({
                "bag": name, "t_start": float(t[k]), "t": tt, "p": P, "p0": p0, "v0": v0, "speed0": sp0, "dur": float(dur),
                "end": reason, "since_block": float(t[k] - last_block),
                "t_wall": float(tt[wall_i[0]]) if len(wall_i) else float("inf"),
            })
            stats["ends"][reason] = stats["ends"].get(reason, 0) + 1
        # one segment per free stretch: skip to the next blocker/break
        k = end + 1
        while k < n and not (blocker[k] or brk[k]):
            k += 1
    return segs


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text())["split"]
    fit = [b for b, s in split.items() if s == "fit"]
    lim, counts = wall_limits(fit)
    mapping = make_mapping(lim)
    print("real ball-centre limits (image frame, fit bags):", {str(k): round(v, 4) for k, v in lim.items()}, counts)
    print("mapping:", {k: round(v, 5) for k, v in mapping.items()})
    names = sorted(split) + sorted(p.stem for p in TRACKS.glob("extra_*.npz"))
    all_segs, summary = [], {"mapping": mapping, "limits": {str(k): v for k, v in lim.items()}, "bags": {}}
    for name in names:
        stats = {"candidates": 0, "short": 0, "slow": 0, "ends": {}}
        segs = segment_bag(name, mapping, stats)
        sp = split.get(name, "extra")
        for s in segs:
            s["split"] = sp
        all_segs += segs
        summary["bags"][name] = {"split": sp, "segments": len(segs), **stats}
        print(f"{name}: {sp}, {len(segs)} segments ({stats})", flush=True)
    for sp in ("fit", "heldout", "extra"):
        ss = [s for s in all_segs if s["split"] == sp]
        if not ss:
            continue
        d = np.array([s["dur"] for s in ss])
        v = np.array([s["speed0"] for s in ss])
        print(f"{sp}: {len(ss)} segments, duration median {np.median(d):.2f} s (>=0.25 s: {np.sum(d >= 0.25)}, >=0.5 s: "
              f"{np.sum(d >= 0.5)}), start speed median {np.median(v):.2f} m/s (p10 {np.percentile(v, 10):.2f}, p90 "
              f"{np.percentile(v, 90):.2f}), with a wall contact {np.mean([np.isfinite(s['t_wall']) for s in ss]):.0%}")
        summary[sp] = {"segments": len(ss), "dur_median": float(np.median(d)), "n_025": int(np.sum(d >= 0.25)),
                       "n_05": int(np.sum(d >= 0.5)), "speed_median": float(np.median(v))}
    np.save(out / "segments.npy", np.array(all_segs, dtype=object), allow_pickle=True)
    (out / "segments.json").write_text(json.dumps(summary, indent=1))
    print("saved", out / "segments.npy")


if __name__ == "__main__":
    main()
