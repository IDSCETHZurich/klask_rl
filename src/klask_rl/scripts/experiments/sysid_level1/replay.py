"""Sys-ID Level 1 (2026-10-30): replay real ball segments in the Isaac sim (CPU only) for parameter sets of one ball
model family, and score them.

Each env runs one (segment, parameter set) pair: the ball starts from the segment's measured start state (straight-line
fit to its first 5 samples) with a chosen spin, the pegs are parked where the real ball did not go in that segment, and
the env records the ball every ``--record-ms`` (physics 1 ms, as training). Nominal values, no randomisation.

Families (one process each: the ball's spin cap is a spawn property):
  drag  - PhysX as in training (spin cap 100 rad/s) + the BallDrag table of s2r12b (per env: decel table, native table,
          scale; zeros = no drag) + Wall_* and Ground materials per env. "old" = startup materials, no drag.
  slide - spin cap ``--max-ang`` rad/s, Ground friction set for a combined ball-board sliding friction, a flat rolling
          drag (BallDrag with its torque), Wall_* material per env.
Parameter set keys: name, wall_e (Wall_* restitution as the config means it: averaged with the ball's 0.8), wall_mu
[static, dynamic] (Wall_* material), ground_mu (drag family: Ground material dynamic; static = 1.5x), decel / native /
scale (drag family; decel_speeds from --decel-speeds), sliding_mu / rolling_b (slide family), spin (start spin as a
fraction of rolling: 0 = no spin, 1 = rolling).

Output npz: per (set, segment) the position error at 0.25 s and 0.5 s, the mean error over the segment and over the
part before the first wall contact; with --save-tracks also the sim positions at the real sample times.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl taskset -c 80-95 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sysid_level1/replay.py --family drag \
      --segments logs/experiments/sysid_level1/segments.npy --split fit --sets sets.json --out out.npz
"""

import argparse
import json
import pathlib
import sys
import time
import traceback

import numpy as np

DECEL_SPEEDS_S2R12B = [0.0, 0.39, 0.41, 0.69, 0.71, 0.85, 1.25, 2.0]


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=("drag", "slide"), required=True)
    parser.add_argument("--segments", required=True)
    parser.add_argument("--split", default="fit", help="fit, heldout, extra, test (heldout+extra) or all")
    parser.add_argument("--subsample", type=int, default=0, help="use every k-th segment (0/1 = all)")
    parser.add_argument("--sets", required=True, help="JSON list of parameter sets (or a .json file)")
    parser.add_argument("--batch", type=int, default=1024, help="envs per simulation batch")
    parser.add_argument("--record-ms", type=int, default=5)
    parser.add_argument("--max-ang", type=float, default=1000.0, help="slide family: ball spin cap [rad/s]")
    parser.add_argument("--decel-speeds", default=json.dumps(DECEL_SPEEDS_S2R12B))
    parser.add_argument("--save-tracks", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.device = "cpu"
    launcher = AppLauncher(args)
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


def load_segments(path, split, subsample):
    segs = list(np.load(path, allow_pickle=True))
    if split == "test":
        segs = [s for s in segs if s["split"] in ("heldout", "extra")]
    elif split != "all":
        segs = [s for s in segs if s["split"] == split]
    if subsample and subsample > 1:
        segs = segs[::subsample]
    return segs


def park_spots(segs):
    """Per segment the parking spots of peg 1 (y < 0 half) and peg 2 (y > 0): the candidate farthest from the real path."""
    xs = np.linspace(-0.15, 0.15, 7)
    ys1 = np.linspace(-0.20, -0.03, 6)
    ys2 = -ys1
    c1 = np.array([(x, y) for x in xs for y in ys1])
    c2 = np.array([(x, y) for x in xs for y in ys2])
    out = []
    for s in segs:
        p = s["p"]
        d1 = np.min(np.linalg.norm(c1[:, None] - p[None], axis=-1), axis=1)
        d2 = np.min(np.linalg.norm(c2[:, None] - p[None], axis=-1), axis=1)
        out.append((c1[np.argmax(d1)], c2[np.argmax(d2)], min(d1.max(), d2.max())))
    return out


def score(seg, ts, P):
    """Errors of one sim run: ts (T,), P (T, 2) sim positions at ts. Returns (e025, e05, mean, mean_prewall, sim at the
    real sample times)."""
    t, p = seg["t"], seg["p"]
    sim_at = np.c_[np.interp(t, ts, P[:, 0]), np.interp(t, ts, P[:, 1])]
    err = np.linalg.norm(sim_at - p, axis=1)

    def at(tau):
        if t[-1] < tau:
            return np.nan
        i = np.searchsorted(t, tau)
        if i == 0 or i >= len(t) or t[i] - t[i - 1] > 0.03:
            return np.nan
        real = p[i - 1] + (p[i] - p[i - 1]) * (tau - t[i - 1]) / (t[i] - t[i - 1])
        sim = np.array([np.interp(tau, ts, P[:, 0]), np.interp(tau, ts, P[:, 1])])
        return float(np.linalg.norm(sim - real))

    pre = t < seg["t_wall"]
    return at(0.25), at(0.5), float(err.mean()), float(err[pre].mean()) if pre.any() else np.nan, sim_at


def run(args):
    import math

    import gymnasium as gym
    import torch

    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.set_num_threads(args.threads)
    text = args.sets
    if pathlib.Path(text).suffix == ".json" and pathlib.Path(text).exists():
        text = pathlib.Path(text).read_text()
    sets = json.loads(text)
    segs = load_segments(args.segments, args.split, args.subsample)
    S, G = len(sets), len(segs)
    parks = park_spots(segs)
    pairs = [(si, gi) for si in range(S) for gi in range(G)]
    B = min(args.batch, len(pairs))
    dec = max(1, int(args.record_ms))
    print(f"{args.family}: {S} sets x {G} segments ({args.split}) = {len(pairs)} runs in batches of {B}; record every {dec} ms",
          flush=True)

    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = B
    cfg.decimation = dec
    cfg.episode_length_s = 1e5
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)  # as training (no domain_randomization block)
    if args.family == "slide":
        cfg.scene.ball.spawn.rigid_props.max_angular_velocity = math.degrees(args.max_ang)
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    env.reset()
    print(f"physics dt {env.physics_dt}, step dt {env.step_dt}", flush=True)
    klask, ball = env.scene["klask"], env.scene["ball"]
    origins = env.scene.env_origins
    names = klask.joint_names
    jx1, jy1 = names.index("slider_to_peg_1"), names.index("ground_to_slider_1")
    jx2, jy2 = names.index("slider_to_peg_2"), names.index("ground_to_slider_2")
    mat0 = sf._startup_klask_materials(env).clone()
    wall_shape = sf._shape_ids(klask, "Wall_.*")[0]
    ground_shape = sf._shape_ids(klask, "Ground")[0]
    ball_mat = sf.ball_material(env, [0])[0]
    print(f"startup materials: wall {mat0[0, wall_shape].tolist()}, ground {mat0[0, ground_shape].tolist()}, ball "
          f"{ball_mat.tolist()}", flush=True)
    if args.family == "drag":
        speeds = json.loads(args.decel_speeds)
        drag = sf.BallDrag(env, speeds, [0.0] * len(speeds), [0.0] * len(speeds), torque=True)
    else:
        drag = sf.install_rolling_drag(env, 0.0)
    all_ids = torch.arange(B)
    zero = torch.zeros(B, env.action_manager.total_action_dim)

    e025 = np.full((S, G), np.nan)
    e05 = np.full((S, G), np.nan)
    emean = np.full((S, G), np.nan)
    epre = np.full((S, G), np.nan)
    tracks = {} if args.save_tracks else None
    t0 = time.monotonic()
    for bstart in range(0, len(pairs), B):
        batch = pairs[bstart:bstart + B]
        nb = len(batch)
        # --- per-env parameters (unused envs repeat the last pair) ---
        full = batch + [batch[-1]] * (B - nb)
        sp = [sets[si] for si, _ in full]
        sg = [segs[gi] for _, gi in full]
        # materials: back to the startup values, then the set's
        mats = klask.root_physx_view.get_material_properties()
        mats[:] = mat0
        klask.root_physx_view.set_material_properties(mats, all_ids)
        has_wall = [i for i, s in enumerate(sp) if s.get("wall_e") is not None]
        if has_wall:
            ids = torch.tensor(has_wall)
            sf.set_wall_material(env, ids, torch.tensor([float(sp[i]["wall_e"]) for i in has_wall]),
                                 torch.tensor([float(sp[i]["wall_mu"][0]) for i in has_wall]),
                                 torch.tensor([float(sp[i]["wall_mu"][1]) for i in has_wall]))
        if args.family == "drag":
            has_g = [i for i, s in enumerate(sp) if s.get("ground_mu") is not None]
            if has_g:
                ids = torch.tensor(has_g)
                g = torch.tensor([float(sp[i]["ground_mu"]) for i in has_g])
                sf.set_board_material(env, ids, "Ground", None, 1.5 * g, g, quantum=0.0025)
            k = drag.speeds.numel()
            drag.decel[:] = torch.tensor([s.get("decel", [0.0] * k) for s in sp], dtype=torch.float32)
            drag.native[:] = torch.tensor([s.get("native", [0.0] * k) for s in sp], dtype=torch.float32)
            drag.scale[:] = torch.tensor([float(s.get("scale", 1.0)) for s in sp])
        else:
            mu = torch.tensor([float(s["sliding_mu"]) for s in sp])
            sf.set_sliding_friction(env, all_ids, mu)
            b = torch.tensor([float(s["rolling_b"]) for s in sp])
            drag.decel[:] = b[:, None].expand(B, 2)
            drag.native[:] = 0.0
            drag.scale[:] = 1.0
        drag.refresh_mass()
        # --- pegs parked, ball at the start state ---
        jp = klask.data.joint_pos.clone()
        for i, (_, gi) in enumerate(full):
            p1, p2, _ = parks[gi]
            jp[i, jx1], jp[i, jy1], jp[i, jx2], jp[i, jy2] = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
        klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        st = ball.data.default_root_state.clone()
        p0 = torch.tensor(np.array([s["p0"] for s in sg]), dtype=torch.float32)
        v0 = torch.tensor(np.array([s["v0"] for s in sg]), dtype=torch.float32)
        spin = torch.tensor([float(s.get("spin", 0.0)) for s in sp])
        st[:, 0:2] = p0 + origins[:, 0:2]
        st[:, 2] = sf.BALL_Z + origins[:, 2]
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        st[:, 7:9] = v0
        st[:, 9:13] = 0.0
        st[:, 10] = -spin * v0[:, 1] / sf.BALL_RADIUS
        st[:, 11] = spin * v0[:, 0] / sf.BALL_RADIUS
        ball.write_root_state_to_sim(st)
        T = int(math.ceil(max(s["dur"] for s in sg) / env.step_dt)) + 1
        rec = np.zeros((T + 1, B, 2), np.float32)
        rec[0] = p0.numpy()
        for k in range(T):
            env.step(zero)
            rec[k + 1] = (ball.data.root_pos_w[:, 0:2] - origins[:, 0:2]).numpy()
        ts = np.arange(T + 1) * env.step_dt
        for i, (si, gi) in enumerate(batch):
            a, bb, m, pre, sim_at = score(segs[gi], ts, rec[:, i])
            e025[si, gi], e05[si, gi], emean[si, gi], epre[si, gi] = a, bb, m, pre
            if tracks is not None:
                tracks[(si, gi)] = sim_at.astype(np.float32)
        el = time.monotonic() - t0
        done = bstart + nb
        print(f"batch {bstart // B + 1}/{(len(pairs) + B - 1) // B}: {T} steps, {done}/{len(pairs)} runs, {el / 60:.1f} min "
              f"(eta {el / done * (len(pairs) - done) / 60:.1f} min)", flush=True)
    env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if tracks is not None:
        extra["tracks"] = np.array([tracks[(si, gi)] for si in range(S) for gi in range(G)], dtype=object)
    np.savez_compressed(args.out, e025=e025, e05=e05, emean=emean, epre=epre, sets=json.dumps(sets),
                        seg_keys=json.dumps([[s["bag"], s["t_start"]] for s in segs]), split=args.split,
                        family=args.family, park_clear=np.array([p[2] for p in parks]), **extra)
    for si, s in enumerate(sets):
        print(f"[{s.get('name', si)}] err 0.25 s {np.nanmean(e025[si]) * 1e3:.1f} mm (n {np.isfinite(e025[si]).sum()}), "
              f"0.5 s {np.nanmean(e05[si]) * 1e3:.1f} mm (n {np.isfinite(e05[si]).sum()}), segment mean "
              f"{np.nanmean(emean[si]) * 1e3:.1f} mm, before first wall {np.nanmean(epre[si]) * 1e3:.1f} mm", flush=True)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
