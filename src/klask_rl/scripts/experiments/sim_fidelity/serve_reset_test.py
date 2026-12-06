"""Serve kick-offs in the sim vs the rig's real point starts (CPU only, 2026-10-30).

The bare sprite env with env.serve_reset applied by sim_fidelity.apply_sim_fidelity_cfg (the kick-off ball reset as in
training: ball_reset_min_abs_y 0.03, x +-0.15, y +-0.1), short games (0.4 s time-out plus the goal / peg-in-goal
terminations) and both pegs driven by random smooth velocity commands, so every reset finds the pegs somewhere else
(and sometimes in a goal). At each reset it records the pegs just before and just after, and after the reset the ball
and serve bookkeeping; then histograms vs the rig (42 serves: ball median 2.5 cm from a wall, IQR 1.0-6.6; corners 11,
side walls 13, end walls 6, open 12; robot half 20 / user half 22; robot magnet to ball median 17.5 cm, IQR 6-25).

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 112-127 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/serve_reset_test.py --out <npz>
"""

import argparse
import json
import pathlib
import sys
import traceback

import numpy as np

RIG = {"wall_median": 0.025, "wall_q25": 0.010, "wall_q75": 0.066, "categories": [11, 13, 6, 12], "sides": [20, 22],
       "peg_ball_median": 0.175, "peg_ball_q25": 0.06, "peg_ball_q75": 0.25}


def main():
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=420)
    ap.add_argument("--serve", default="{}", help="JSON overrides of the env.serve_reset block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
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


def run(args):
    import gymnasium as gym
    import torch

    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg
    from klask_rl.tasks.manager_based.klask_rl.sim_fidelity import apply_sim_fidelity_cfg
    from klask_rl.tasks.manager_based.klask_rl.utils_manager_based import reset_ball_outside_midline_band

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(8)
    N = args.num_envs
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = N
    cfg.episode_length_s = 0.4
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)
    # the training kick-off (train_dreamer.py with the s2r12 config)
    ev = cfg.events.reset_ball_position
    ev.params["pose_range"]["x"], ev.params["pose_range"]["y"] = (-0.15, 0.15), (-0.1, 0.1)
    ev.func = reset_ball_outside_midline_band
    ev.params["min_abs_y"] = 0.03
    serve = {"enable": True, "p_serve": 1.0, "p_peg_near": 0.5}
    serve.update(json.loads(args.serve))
    apply_sim_fidelity_cfg(cfg, {"serve_reset": serve}, goal_y=0.1755)
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    klask, ball = env.scene["klask"], env.scene["ball"]
    jids = [klask.find_joints([j])[0][0] for j in ("slider_to_peg_1", "ground_to_slider_1", "slider_to_peg_2",
                                                   "ground_to_slider_2")]
    pre = {}
    orig_reset_idx = env._reset_idx

    def reset_idx(env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long)
        pre["ids"], pre["q"] = ids.clone(), klask.data.joint_pos[ids][:, jids].clone()
        orig_reset_idx(env_ids)

    env._reset_idx = reset_idx
    env.reset()
    rows = []
    g = torch.Generator().manual_seed(args.seed)
    vel = torch.zeros(N, 4)
    for t in range(args.steps):
        if t % 8 == 0:
            vel = (torch.rand(N, 4, generator=g) * 2 - 1) * 0.6
        pre.clear()
        env.step(vel)
        if "ids" not in pre:
            continue
        ids = pre["ids"]
        info = env.serve_info
        q_after = klask.data.joint_pos[ids][:, jids]
        ballxy = (ball.data.root_pos_w[ids, 0:2] - env.scene.env_origins[ids, 0:2])
        bvel = ball.data.root_lin_vel_w[ids, 0:2].norm(dim=-1)
        for i, e in enumerate(ids.tolist()):
            rows.append({
                "t": t, "env": e, "serve": bool(info["serve"][e]), "side": float(info["side"][e]),
                "category": int(info["category"][e]), "peg_near": bool(info["peg_near"][e]),
                "moved_from_goal": info["peg_moved_from_goal"][e].tolist(), "fallback": bool(info["fallback"][e]),
                "q_before": pre["q"][i].tolist(), "q_after": q_after[i].tolist(), "ball": ballxy[i].tolist(),
                "ball_speed": float(bvel[i]),
            })
    env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rows))
    report(rows, args.out)


def report(rows, out):
    hx, hyp, hyn = 0.16, 0.2151, 0.2089
    s = [r for r in rows if r["serve"]]
    print(f"\n=== Serve resets: {len(rows)} resets, {len(s)} serves, {sum(r['fallback'] for r in s)} fallbacks ===")
    ball = np.array([r["ball"] for r in s])
    dw = np.minimum.reduce([hx - ball[:, 0], ball[:, 0] + hx, hyp - ball[:, 1], ball[:, 1] + hyn])
    q = lambda a: f"median {np.median(a) * 100:.1f} cm, IQR {np.percentile(a, 25) * 100:.1f}-{np.percentile(a, 75) * 100:.1f}"
    print(f"ball centre to nearest wall: sim {q(dw)} | rig median 2.5, IQR 1.0-6.6")
    print(f"ball speed after the reset: max {max(r['ball_speed'] for r in s):.4f} m/s (at rest)")
    cats = np.bincount([r["category"] for r in s], minlength=4)
    rig = np.array(RIG["categories"]) / sum(RIG["categories"])
    names = ("corner", "side wall", "end wall", "open")
    print("categories: " + ", ".join(f"{n} {c / len(s):.0%} (rig {r_:.0%})" for n, c, r_ in zip(names, cats, rig)))
    # geometric re-classification (near = within 5 cm of a wall face)
    near_side = np.minimum(hx - ball[:, 0], ball[:, 0] + hx) < 0.05
    near_end = np.minimum(hyp - ball[:, 1], ball[:, 1] + hyn) < 0.05
    geo = np.select([near_side & near_end, near_side, near_end], [0, 1, 2], 3)
    gc = np.bincount(geo, minlength=4)
    print("  re-classified from the position (5 cm): " + ", ".join(f"{n} {c / len(s):.0%}" for n, c in zip(names, gc)))
    sides = np.array([r["side"] for r in s])
    print(f"serving half: peg-1 half (y<0) {np.mean(sides < 0):.0%}, peg-2 half {np.mean(sides > 0):.0%} "
          f"(rig robot 20 / user 22); ball |y| min {np.abs(ball[:, 1]).min() * 100:.1f} cm")
    # pegs kept: serves where no peg was moved
    kept = [r for r in s if not r["peg_near"] and not any(r["moved_from_goal"])]
    dq = np.array([np.abs(np.array(r["q_after"]) - np.array(r["q_before"])).max() for r in kept])
    print(f"pegs kept where the point ended: {len(kept)} serves, max |joint after - before| {dq.max() * 1000:.4f} mm")
    mg = [r for r in s if any(r["moved_from_goal"])]
    print(f"pegs moved out of their goal: {len(mg)} serves ({len(mg) / len(s):.1%})")
    if mg:
        d_goal = []
        for r in mg:
            qa = np.array(r["q_after"])
            for k, moved in enumerate(r["moved_from_goal"]):
                if moved:
                    gy = -0.1755 if k == 0 else 0.1755
                    d_goal.append(np.hypot(qa[2 * k], qa[2 * k + 1] - gy))
        print(f"  distance peg - goal centre after the move: min {min(d_goal) * 100:.2f} cm (goal circle 1.9 cm)")
    # server's peg to ball
    def server_dist(r):
        k = 0 if r["side"] < 0 else 1
        qa = r["q_after"]
        return float(np.hypot(qa[2 * k] - r["ball"][0], qa[2 * k + 1] - r["ball"][1]))

    near = np.array([server_dist(r) for r in s if r["peg_near"]])
    far = np.array([server_dist(r) for r in s if not r["peg_near"]])
    allp = np.array([server_dist(r) for r in s])
    print(f"server's peg to ball: peg-near serves ({len(near)}, {len(near) / len(s):.0%}) {q(near)}, min "
          f"{near.min() * 100:.1f} max {near.max() * 100:.1f} cm; other serves {q(far)} | rig robot magnet {RIG['peg_ball_median'] * 100} "
          f"cm (IQR 6-25); all serves {q(allp)}")
    np.savez(out, wall=dw, cats=cats, geo=gc, sides=sides, near=near, far=far, ball=ball)
    print(f"saved {out}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        rows = json.loads(pathlib.Path(sys.argv[2]).read_text())
        report(rows, pathlib.Path(sys.argv[2]).with_suffix(".npz"))
    else:
        main()
