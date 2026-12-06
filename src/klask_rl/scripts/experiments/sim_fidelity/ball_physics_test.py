"""Scripted ball-physics measurement in the sim (CPU only, 2026-10-30), measured like the rig session measures the table.

The ball is launched with no pegs in the way (both pegs parked in far corners; data within 6 cm of a peg dropped) from
random places on the board, in random directions, at 0.3-1.6 m/s, with no spin (like a peg hit; ``roll`` rounds: rolling
spin), and runs free for a few seconds with its wall bounces. Recorded at the env step (50 Hz, as the rig's camera):
  - wall bounces: the normal and tangential velocity after / before, from straight-line fits to the positions in the
    60 ms before and after the impact (excluding the two frames around it), side walls and end walls separately, by
    impact speed; plus the ratio of PhysX's own velocities on the frames just before / after;
  - rolling deceleration by speed: -(|v|(t+20 ms) - |v|(t-20 ms)) / 40 ms on frames more than 3 cm from every wall and
    6 cm from both pegs and 60 ms from a bounce, in the rig's speed bins, all frames and rolling / sliding frames apart.
Several parameter sets run side by side in one session (envs split into blocks); each set is an env.ball_physics block
(``--sets`` JSON list or file; ``{}`` = the current sim), applied with sim_fidelity's own setters.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 112-127 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/ball_physics_test.py \
      --sets sets.json --out logs/experiments/s2r12b_sim_fidelity/physics_baseline.npz
"""

import argparse
import json
import pathlib
import sys
import time
import traceback

import numpy as np

RIG = {  # rig session 2026-10-30, raw detections of game g27
    "side_normal": 0.50, "side_tangential": 0.74, "end_normal": 0.51,
    "decel": {"0.2-0.4": 0.09, "0.4-0.7": 0.19, "0.7-1.0": 1.08, "1.0-1.5": 1.36},
}
SIM_BEFORE_RIG_SESSION = {"bounce": 0.77, "decel": {"0.2-0.4": 0.00, "0.4-0.7": 0.33, "0.7-1.0": 0.88, "1.0-1.5": 0.88}}
BINS = [(0.2, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 1.5)]
DT = 0.02


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", default="[{}]", help="JSON list of env.ball_physics-like dicts (or a .json file)")
    parser.add_argument("--envs-per-set", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3, help="free rounds with zero spin")
    parser.add_argument("--roll-rounds", type=int, default=1, help="free rounds launched rolling")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--peg-check", action="store_true", help="first drive both pegs with the same commands in every set")
    parser.add_argument("--config", default=None,
                        help="a training config: its env.ball_physics block is applied through sim_fidelity's own event "
                             "(apply_sim_fidelity_cfg), as in training; --sets is then ignored")
    parser.add_argument("--no-spread", action="store_true", help="with --config: per-game spreads set to 0 (nominal values)")
    parser.add_argument("--threads", type=int, default=12)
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


def load_sets(text):
    p = pathlib.Path(text)
    if p.suffix == ".json" and p.exists():
        text = p.read_text()
    sets = json.loads(text)
    for i, s in enumerate(sets):
        s.setdefault("name", f"set{i}")
    return sets


def run(args):
    import gymnasium as gym
    import torch

    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "dreamer" / "r2dreamer"))  # envs.isaaclab (the env's entry point)
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    block = None
    if args.config:
        import yaml

        block = yaml.safe_load(pathlib.Path(args.config).read_text())["env"]["ball_physics"]
        if args.no_spread:
            block["wall_restitution_spread"] = 0.0
            block["decel_spread"] = 0.0
        sets = [{"name": f"{pathlib.Path(args.config).stem}{' (no spread)' if args.no_spread else ''}", "config": block}]
    else:
        sets = load_sets(args.sets)
    S, E = len(sets), args.envs_per_set
    N = S * E
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = N
    cfg.episode_length_s = 10000.0
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)
    if block is not None:
        sf.apply_sim_fidelity_cfg(cfg, {"ball_physics": block})
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    env.reset()
    klask, ball = env.scene["klask"], env.scene["ball"]
    if block is not None:
        info = env.ball_physics_info
        print(f"per-game draws: wall restitution {info['wall_restitution'].min().item():.3f}-"
              f"{info['wall_restitution'].max().item():.3f}, decel scale {info['decel_scale'].min().item():.3f}-"
              f"{info['decel_scale'].max().item():.3f}", flush=True)
    origins = env.scene.env_origins
    names = klask.joint_names

    # --- parameter sets ---
    speeds = None
    for s in ([] if block is not None else sets):
        if s.get("decel") is not None:
            sp = [float(v) for v in s["decel_speeds"]]
            if speeds is not None and sp != speeds:
                raise ValueError("all sets with a drag need the same decel_speeds")
            speeds = sp
    if speeds is not None:
        k = len(speeds)
        env.ball_drag = sf.BallDrag(env, speeds, [0.0] * k, [0.0] * k, torque=True)
    for i, s in enumerate([] if block is not None else sets):
        ids = torch.arange(i * E, (i + 1) * E)
        if s.get("wall_restitution") is not None or "wall_dynamic_friction" in s:
            sf.set_wall_material(env, ids, float(s.get("wall_restitution", 0.9)), float(s.get("wall_static_friction", 0.09)),
                                 float(s.get("wall_dynamic_friction", 0.06)))
        if "ground_dynamic_friction" in s or "ground_static_friction" in s:  # tests only (pegs touch the ground)
            sf.set_board_material(env, ids, "Ground", None, s.get("ground_static_friction"), s.get("ground_dynamic_friction"))
        if speeds is not None:
            if s.get("decel") is not None:
                env.ball_drag.decel[ids] = torch.tensor([float(v) for v in s["decel"]])
                env.ball_drag.native[ids] = torch.tensor([float(v) for v in s.get("native_decel", [0.0] * len(speeds))])
                env.ball_drag.scale[ids] = float(s.get("scale", 1.0))
                if "drag_torque" in s and not s["drag_torque"]:
                    raise ValueError("drag_torque false is per run, not per set")
            else:
                env.ball_drag.decel[ids] = 0.0
                env.ball_drag.native[ids] = 0.0
    mats = klask.root_physx_view.get_material_properties()
    wall_ids = sf._shape_ids(klask, "Wall_.*")
    for i, s in enumerate(sets):
        drag = getattr(env, "ball_drag", None)
        print(f"set {i} {s['name']}: wall material {mats[i * E, wall_ids[0]].tolist()}, drag "
              f"{None if drag is None else drag.decel[i * E].tolist()} native "
              f"{None if drag is None else drag.native[i * E].tolist()}", flush=True)

    zero = torch.zeros(N, env.action_manager.total_action_dim)
    park = {"slider_to_peg_1": 0.155, "ground_to_slider_1": -0.205, "slider_to_peg_2": -0.155, "ground_to_slider_2": 0.205}

    def park_pegs():
        jp = klask.data.joint_pos.clone()
        for j, val in park.items():
            jp[:, names.index(j)] = val
        klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))

    def launch(pos, vel, spin):
        st = ball.data.default_root_state.clone()
        st[:, 0:2] = pos + origins[:, 0:2]
        st[:, 2] = sf.BALL_Z + origins[:, 2]
        st[:, 7:9] = vel
        st[:, 9:13] = 0.0
        if spin:  # rolling: omega = (z x v) / r
            st[:, 10] = -vel[:, 1] / sf.BALL_RADIUS
            st[:, 11] = vel[:, 0] / sf.BALL_RADIUS
        ball.write_root_state_to_sim(st)

    def record(steps):
        P, V, W = [], [], []
        for _ in range(steps):
            env.step(zero)
            P.append((ball.data.root_pos_w[:, 0:2] - origins[:, 0:2]).clone())
            V.append(ball.data.root_lin_vel_w[:, 0:2].clone())
            W.append(ball.data.root_ang_vel_w.clone())
        return torch.stack(P).numpy(), torch.stack(V).numpy(), torch.stack(W).numpy()

    t0 = time.monotonic()
    # --- peg check: the same velocity commands in every set; do the sets' materials change the arm's motion? ---
    if args.peg_check:
        jp = klask.data.joint_pos.clone()
        jp[:, names.index("slider_to_peg_1")] = 0.0
        jp[:, names.index("ground_to_slider_1")] = -0.11
        jp[:, names.index("slider_to_peg_2")] = 0.0
        jp[:, names.index("ground_to_slider_2")] = 0.11
        klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        launch(torch.tensor([0.15, 0.0]).expand(N, 2), torch.zeros(N, 2), spin=False)
        qv = []
        for t in range(100):
            ph = 2 * np.pi * t * DT
            act = torch.tensor([0.5 * np.sin(ph), 0.4 * np.cos(1.3 * ph), 0.5 * np.cos(ph), 0.4 * np.sin(1.7 * ph)],
                               dtype=torch.float32).expand(N, 4)
            env.step(act)
            qv.append(klask.data.joint_vel.clone())
        qv = torch.stack(qv)  # (T, N, J)
        ref = qv[:, 0:E].mean(1)
        for i, s in enumerate(sets):
            d = (qv[:, i * E:(i + 1) * E] - ref[:, None]).abs().max().item()
            print(f"peg check {s['name']}: max |joint velocity - set 0| = {d:.2e} m/s (|v| up to {qv.abs().max().item():.2f})",
                  flush=True)
    # --- wall faces: slow balls (0.05 m/s) into each of the four walls ---
    park_pegs()
    faces = {}
    for wall, (p0, v0) in {"+x": ((0.12, 0.0), (0.05, 0.0)), "-x": ((-0.12, 0.0), (-0.05, 0.0)),
                           "+y": ((0.05, 0.17), (0.0, 0.05)), "-y": ((0.05, -0.17), (0.0, -0.05))}.items():
        launch(torch.tensor(p0).expand(N, 2), torch.tensor(v0).expand(N, 2), spin=True)
        P, _, _ = record(60)
        axis = 0 if "x" in wall else 1
        ext = P[:, :, axis].max() if wall[0] == "+" else P[:, :, axis].min()
        faces[wall] = float(ext + (sf.BALL_RADIUS if wall[0] == "+" else -sf.BALL_RADIUS))
    print("wall faces (ball centre extreme +- radius):", {k: round(v, 4) for k, v in faces.items()}, flush=True)

    # --- free runs ---
    steps = int(round(args.duration / DT))
    rec = {"P": [], "V": [], "W": [], "roll": []}
    g = np.random.default_rng(args.seed)
    for r in range(args.rounds + args.roll_rounds):
        park_pegs()
        pos = np.stack([g.uniform(-0.11, 0.11, N), g.uniform(-0.15, 0.15, N)], -1)
        ang = g.uniform(-np.pi, np.pi, N)
        sp = g.uniform(0.3, 1.6, N)
        vel = np.stack([np.cos(ang), np.sin(ang)], -1) * sp[:, None]
        rolling = r >= args.rounds
        launch(torch.tensor(pos, dtype=torch.float32), torch.tensor(vel, dtype=torch.float32), spin=rolling)
        P, V, W = record(steps)
        for key, val in (("P", P), ("V", V), ("W", W)):
            rec[key].append(val)
        rec["roll"].append(rolling)
        print(f"round {r + 1}/{args.rounds + args.roll_rounds} ({'rolling' if rolling else 'no spin'}) "
              f"{(time.monotonic() - t0) / 60:.1f} min", flush=True)
    env.close()
    P = np.stack(rec["P"])  # (R, T, N, 2)
    V = np.stack(rec["V"])
    W = np.stack(rec["W"])
    roll = np.array(rec["roll"])
    pegs = np.array([[park["slider_to_peg_1"], park["ground_to_slider_1"]], [park["slider_to_peg_2"], park["ground_to_slider_2"]]])
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, P=P, V=V, W=W, roll=roll, pegs=pegs, faces=json.dumps(faces), sets=json.dumps(sets),
                        envs_per_set=E)
    print(f"saved {out}", flush=True)
    summary = analyse(P, V, W, roll, pegs, faces, sets, E)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print_summary(summary)


# ---------------------------------------------------------------------------------------------------------------------
# Analysis (numpy only; also usable on a saved .npz: python ball_physics_test.py --analyse file.npz)
# ---------------------------------------------------------------------------------------------------------------------


def _fit_slope(t, x):
    t = t - t.mean()
    return float((t * (x - x.mean())).sum() / (t * t).sum())


def analyse(P, V, W, roll, pegs, faces, sets, E):
    R, T, N, _ = P.shape
    r_b = 0.007
    hx_p, hx_n, hy_p, hy_n = faces["+x"], -faces["-x"], faces["+y"], -faces["-y"]
    res = {}
    for si, s in enumerate(sets):
        cols = range(si * E, (si + 1) * E)
        bounces = {"side": [], "end": []}
        decel = {part: {b: [] for b in BINS} for part in ("all", "rolling", "sliding", "launched_rolling")}
        for r in range(R):
            for n in cols:
                p, v, w = P[r, :, n], V[r, :, n], W[r, :, n]
                dpeg = np.min(np.linalg.norm(p[:, None, :] - pegs[None], axis=-1), axis=1)
                dwall = np.minimum.reduce([hx_p - p[:, 0], p[:, 0] + hx_n, hy_p - p[:, 1], p[:, 1] + hy_n])
                events = np.zeros(T, bool)
                # bounces: sign flip of the velocity normal to a wall, next to that wall
                for kind, axis, faces_ax in (("side", 0, (hx_p, hx_n)), ("end", 1, (hy_p, hy_n))):
                    other = 1 - axis
                    for k in range(1, T):
                        a, b = v[k - 1, axis], v[k, axis]
                        if a * b >= 0 or abs(a) < 0.05:
                            continue
                        near = (faces_ax[0] - max(p[k - 1, axis], p[k, axis]) < 0.02) if a > 0 else \
                               (min(p[k - 1, axis], p[k, axis]) + faces_ax[1] < 0.02)
                        if not near:
                            continue
                        events[max(0, k - 4):k + 4] = True
                        lo, hi = k - 4, k + 4  # frames k-4..k-1 before, k..k+3 after; 60 ms spans
                        if lo < 0 or hi > T or dpeg[lo:hi].min() < 0.06:
                            continue
                        # another wall within the windows (a corner) -> skip
                        oth = (hy_p, hy_n) if axis == 0 else (hx_p, hx_n)
                        if np.min(np.minimum(oth[0] - p[lo:hi, other], p[lo:hi, other] + oth[1])) < 0.02:
                            continue
                        tb, ta = np.arange(lo, k) * DT, np.arange(k, hi) * DT
                        vn_b, vn_a = _fit_slope(tb, p[lo:k, axis]), _fit_slope(ta, p[k:hi, axis])
                        vt_b, vt_a = _fit_slope(tb, p[lo:k, other]), _fit_slope(ta, p[k:hi, other])
                        # the after-window must not contain the next bounce
                        if np.ptp(np.sign(v[k:hi, axis])) > 0 or np.ptp(np.sign(v[lo:k, axis])) > 0:
                            continue
                        bounces[kind].append([abs(vn_b), abs(vn_a), vt_b, vt_a, abs(v[k - 1, axis]), abs(v[k, axis]),
                                              v[k - 1, other], v[k, other]])
                # deceleration
                s_ = np.linalg.norm(v, axis=-1)
                slip = np.hypot(v[:, 0] - r_b * w[:, 1], v[:, 1] + r_b * w[:, 0])
                free = (dwall > 0.03) & (dpeg > 0.06) & ~events
                for k in range(1, T - 1):
                    if not (free[k - 1] and free[k] and free[k + 1]):
                        continue
                    a = -(s_[k + 1] - s_[k - 1]) / (2 * DT)
                    for b in BINS:
                        if b[0] <= s_[k] < b[1]:
                            if roll[r]:  # rounds launched rolling: reported apart
                                decel["launched_rolling"][b].append(a)
                                continue
                            decel["all"][b].append(a)
                            decel["rolling" if slip[k] < 0.02 else "sliding"][b].append(a)
        out = {"name": s["name"], "params": s}
        for kind, rows in bounces.items():
            arr = np.array(rows).reshape(-1, 8)
            ok = arr[:, 0] > 0.1
            arr = arr[ok]
            tan_ok = np.abs(arr[:, 2]) > 0.1
            out[f"{kind}_n"] = int(len(arr))
            out[f"{kind}_normal_fit"] = float(np.median(arr[:, 1] / arr[:, 0])) if len(arr) else None
            out[f"{kind}_normal_physx"] = float(np.median(arr[:, 5] / arr[:, 4])) if len(arr) else None
            out[f"{kind}_tangential_fit"] = float(np.median(arr[tan_ok, 3] / arr[tan_ok, 2])) if tan_ok.any() else None
            out[f"{kind}_tangential_physx"] = float(np.median(arr[tan_ok, 7] / arr[tan_ok, 6])) if tan_ok.any() else None
            by = {}
            for lo, hi in ((0.1, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 2.0)):
                m = (arr[:, 0] >= lo) & (arr[:, 0] < hi)
                by[f"{lo}-{hi}"] = [float(np.median(arr[m, 1] / arr[m, 0])) if m.sum() else None, int(m.sum())]
            out[f"{kind}_normal_by_impact_speed"] = by
        for part, d in decel.items():
            out[f"decel_{part}"] = {f"{b[0]}-{b[1]}": [float(np.mean(x)) if len(x) else None, int(len(x))] for b, x in d.items()}
        res[s["name"]] = out
    return res


def print_summary(summary):
    print("\n=== Ball physics (sim, measured like the rig) ===")
    print(f"rig: side normal {RIG['side_normal']} tangential {RIG['side_tangential']} end normal {RIG['end_normal']}; "
          f"decel {RIG['decel']}")
    for name, o in summary.items():
        print(f"\n[{name}] {o['params']}")
        for kind in ("side", "end"):
            nf, tp = o[f"{kind}_normal_fit"], o[f"{kind}_tangential_fit"]
            print(f"  {kind:4s} bounces n={o[f'{kind}_n']:4d}: normal fit {nf if nf is None else round(nf, 3)} "
                  f"(physx {o[f'{kind}_normal_physx'] and round(o[f'{kind}_normal_physx'], 3)}), tangential fit "
                  f"{tp if tp is None else round(tp, 3)} (physx {o[f'{kind}_tangential_physx'] and round(o[f'{kind}_tangential_physx'], 3)}); "
                  f"normal by impact speed {o[f'{kind}_normal_by_impact_speed']}")
        for part in ("all", "rolling", "sliding", "launched_rolling"):
            d = o[f"decel_{part}"]
            print(f"  decel {part:16s}: " + ", ".join(f"{k}: {v[0]:.3f} (n={v[1]})" if v[0] is not None else f"{k}: - " for k, v in d.items()))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--analyse":
        d = np.load(sys.argv[2])
        s = analyse(d["P"], d["V"], d["W"], d["roll"], d["pegs"], json.loads(str(d["faces"])), json.loads(str(d["sets"])),
                    int(d["envs_per_set"]))
        print_summary(s)
    else:
        main()
