"""CPU checks of env.goal_model in the TRAINING env (train_dreamer._make_env, config-sprite-final), 2026-11-16.

Shots at Peg_1's hole (goal_conceded, centre (0, -goal_hole_y)); its end wall's ball-centre limit is 26.4 mm behind
the hole centre, as on the rig (26.5 mm). The opponent (random actions) cannot reach this half; the learner's peg gets
zero commands and sits in its serve corner, 14 cm to the side. Every trial window: the goal model's per-hole state is
cleared, the ball is written at its start (rolling: spin = v / r), then W env steps run.

--mode grid    scripted shots: offsets x speeds x angles, `--repeats` each (fitted capture probability check)
--mode replay  the rig attempts' approach conditions (out/cv_predictions.csv: anchor point and velocity of the incoming
               line, hole frame), `--repeats` each; the hole frame's w maps to +x or -x at random
Run with ++env.goal_model.mode=rule (the fitted rule decides; dish and rim act) or mode=shadow (the stock rule decides
and the fitted rule only watches the unmodified path). Writes <out>.npz with one row per trial.

    cd /opt/klask_goal_model && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 19 taskset -c 48-63 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/goal_model/goal_shots.py --mode grid --out ...
"""

import argparse
import csv
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-final")
ap.add_argument("--mode", choices=("grid", "replay"), default="grid")
ap.add_argument("--num-envs", type=int, default=96)
ap.add_argument("--repeats", type=int, default=20)
ap.add_argument("--window", type=int, default=20, help="env steps per trial (20 ms each)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--replay-csv", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--overrides", nargs="*", default=[])
args, _ = ap.parse_known_args()

ROOT = pathlib.Path(args.code_root).resolve()
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402

assert pathlib.Path(td.__file__).resolve().is_relative_to(ROOT), (td.__file__, ROOT)


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper
BALL_R = 0.007
BALL_Z = 0.032


def grid_trials(rep):
    import numpy as np

    rows = []
    for th in (0.0, 30.0, 60.0):
        for b in (0.0, 0.004, 0.008, 0.012, 0.016, 0.020):
            for v in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4):
                for _ in range(rep):
                    # hole frame: direction at angle th from +u (toward the end wall), line offset b to its left;
                    # start 30 mm before the closest point
                    d = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
                    perp = np.array([-d[1], d[0]])
                    a = b * perp - 0.030 * d
                    rows.append(dict(a_u=a[0], a_w=a[1], vu=v * d[0], vw=v * d[1], b=b, v=v, theta=th, y=-1))
    return rows


def replay_trials(path, rep):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for _ in range(rep):
                rows.append(dict(a_u=float(r["a_u"]), a_w=float(r["a_w"]), vu=float(r["vu"]), vw=float(r["vw"]),
                                 b=float(r["absb_mm"]) / 1e3, v=float(r["v"]), theta=float(r["theta"]), y=int(r["y"]),
                                 day=r["day"]))
    return rows


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    GlobalHydra.instance().clear()
    base = ["device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}", f"seed={args.seed}",
            f"logdir={out.parent}/logdir_{out.name}", "++env.ball_stall.enable=false",
            "++env.random_episode_length.enable=false", "++env.episode_length_s=10000"]
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=base + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    u = vec._env.unwrapped
    gm = getattr(u, "goal_model", None)
    if gm is None:
        raise SystemExit("needs ++env.goal_model.enable=true")
    n = u.num_envs
    ball = u.scene["ball"]
    org = u.scene.env_origins
    goal = u.termination_manager.get_term_cfg("goal_conceded").params["goal"]
    hole = gm.hole_index(goal)
    c = torch.tensor([goal[0], goal[1]])
    usign = -1.0 if goal[1] < 0 else 1.0  # hole frame u along usign * y
    print(f"hole {goal} (index {hole}), mode {gm.cfg['mode']}, params "
          + ", ".join(f"{k} {getattr(gm, k)}" for k in ("R", "R_out", "a_f", "t_c0", "sigma", "p_skip", "p_max", "v_h", "s_h", "k_n", "k_t", "v_t_min")),
          flush=True)
    torch.manual_seed(args.seed)
    gen = np.random.default_rng(args.seed)
    trials = grid_trials(args.repeats) if args.mode == "grid" else replay_trials(args.replay_csv, args.repeats)
    order = gen.permutation(len(trials))
    trials = [trials[i] for i in order]
    wsign = gen.choice([-1.0, 1.0], size=len(trials))
    n_win = (len(trials) + n - 1) // n
    res = {k: np.full(len(trials), np.nan) for k in ("captured", "route", "old_term", "new_term", "n_pass", "n_rim",
                                                       "last_t_acc", "min_d", "reset")}
    vec.reset()
    done = torch.zeros(n, dtype=torch.bool)
    act = torch.zeros(n, 2)
    t0 = time.monotonic()
    for w in range(n_win):
        idx = np.arange(w * n, min((w + 1) * n, len(trials)))
        m = len(idx)
        A = np.array([[trials[i]["a_u"], trials[i]["a_w"], trials[i]["vu"], trials[i]["vw"]] for i in idx])
        ws = wsign[idx]
        # hole frame -> env frame: x = w * wsign, y = cy + usign * u
        px = c[0].item() + ws * A[:, 1]
        py = c[1].item() + usign * A[:, 0]
        vx = ws * A[:, 3]
        vy = usign * A[:, 2]
        ids = torch.arange(m)
        pose = torch.zeros(m, 7)
        pose[:, 0] = torch.tensor(px, dtype=torch.float32) + org[:m, 0]
        pose[:, 1] = torch.tensor(py, dtype=torch.float32) + org[:m, 1]
        pose[:, 2] = BALL_Z + org[:m, 2]
        pose[:, 3] = 1.0
        vel = torch.zeros(m, 6)
        vel[:, 0] = torch.tensor(vx, dtype=torch.float32)
        vel[:, 1] = torch.tensor(vy, dtype=torch.float32)
        vel[:, 3] = -vel[:, 1] / BALL_R
        vel[:, 4] = vel[:, 0] / BALL_R
        ball.write_root_pose_to_sim(pose, env_ids=ids)
        ball.write_root_velocity_to_sim(vel, env_ids=ids)
        # unused envs: ball parked mid-board at rest
        if m < n:
            rest = torch.arange(m, n)
            p2 = torch.zeros(n - m, 7); p2[:, 0:3] = org[m:n] + torch.tensor([0.0, 0.05, BALL_Z]); p2[:, 3] = 1.0
            ball.write_root_pose_to_sim(p2, env_ids=rest)
            ball.write_root_velocity_to_sim(torch.zeros(n - m, 6), env_ids=rest)
        gm.inside[:] = False
        gm.dish_off[:] = False
        gm.t_acc[:] = 0.0
        gm.captured[:] = False
        gm.route[:] = 0
        cap0 = (gm.n_drop + gm.n_hop)[:, hole].clone()
        drop0 = gm.n_drop[:, hole].clone()
        hop0 = gm.n_hop[:, hole].clone()
        rim0 = gm.n_rim[:, hole].clone()
        pas0 = gm.n_pass[:, hole].clone()
        route = torch.zeros(n, dtype=torch.int8)
        old_t = torch.zeros(n, dtype=torch.bool)
        new_t = torch.zeros(n, dtype=torch.bool)
        reset = torch.zeros(n, dtype=torch.bool)
        min_d = torch.full((n,), 9.0)
        alive = torch.ones(n, dtype=torch.bool)  # until this trial's episode ends
        for s in range(args.window):
            r_before = gm.route[:, hole].clone()
            trans, done = vec.step(act, done)
            tm = u.termination_manager
            term = tm.get_term("goal_conceded")
            if gm.cfg["mode"] == "rule":
                new_t |= term & alive
            else:
                old_t |= term & alive
            route = torch.where((route == 0) & alive & (r_before > 0), r_before, route)
            ended = torch.as_tensor(u.reset_buf).bool()
            reset |= ended & alive & ~term
            bp = ball.data.root_pos_w[:, 0:2] - org[:, 0:2]
            dd = (bp - c[None]).norm(dim=-1)
            min_d = torch.where(alive & ~ended, torch.minimum(min_d, dd), min_d)
            alive &= ~ended
        route = torch.zeros(n, dtype=torch.int8)
        route = torch.where((gm.n_drop[:, hole] - drop0) > 0, torch.ones_like(route), route)
        route = torch.where((gm.n_hop[:, hole] - hop0) > 0, torch.full_like(route, 2), route)
        capt = ((gm.n_drop + gm.n_hop)[:, hole] - cap0) > 0
        res["captured"][idx] = capt[:m].numpy()
        res["route"][idx] = route[:m].numpy()
        res["old_term"][idx] = old_t[:m].numpy()
        res["new_term"][idx] = new_t[:m].numpy()
        res["n_pass"][idx] = (gm.n_pass[:, hole] - pas0)[:m].numpy()
        res["n_rim"][idx] = (gm.n_rim[:, hole] - rim0)[:m].numpy()
        res["last_t_acc"][idx] = gm.last_t_acc[:m, hole].numpy()
        res["min_d"][idx] = min_d[:m].numpy()
        res["reset"][idx] = reset[:m].numpy()
        if w % 5 == 0 or w == n_win - 1:
            done_n = idx[-1] + 1
            print(f"window {w + 1}/{n_win}: {(time.monotonic() - t0) / (w + 1):.1f} s/window; captured so far "
                  f"{np.nanmean(res['captured'][:done_n]):.3f}, old-rule terminations {np.nanmean(res['old_term'][:done_n]):.3f}",
                  flush=True)
    cols = {k: np.array([t[k] for t in trials]) for k in ("a_u", "a_w", "vu", "vw", "b", "v", "theta", "y")}
    if args.mode == "replay":
        cols["day"] = np.array([t["day"] for t in trials])
    from klask_rl.tasks.manager_based.klask_rl.goal_model import PARAM_KEYS

    np.savez_compressed(str(out) + ".npz", wsign=wsign, mode=gm.cfg["mode"], param_names=np.array(PARAM_KEYS),
                        params=np.array([getattr(gm, k) for k in PARAM_KEYS]), **cols, **res)
    print(f"saved {out}.npz: {len(trials)} trials, captured {np.nanmean(res['captured']):.3f}, "
          f"old-rule {np.nanmean(res['old_term']):.3f}, new-rule terminations {np.nanmean(res['new_term']):.3f}, "
          f"other resets {np.nanmean(res['reset']):.3f}", flush=True)
    vec._env.close()


if __name__ == "__main__":
    import os
    import traceback

    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
