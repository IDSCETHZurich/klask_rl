"""CPU checks of the sys-ID new recipe switches in the TRAINING env (train_dreamer._make_env), 2026-11-18.

--checks (comma list, run in this order in one process):
  wall     slow and fast balls rolled straight at both end walls (x = +-0.08 m, away from the holes and the corner
           pegs; pegs held still): per physics step ball record -> the ball-centre stop y (max |y|), the wall face
           (stop + 7 mm), the stop behind each hole centre (|stop| - goal_hole_y), the normal speed kept after the
           bounce, and N's bounce counters when the learned ball model is on.
  keepout  both pegs first go to a staging point 70 mm from their own hole (16 directions), then dive at full speed
           (1.2 m/s command) straight at the hole centre for 1 s: the closest peg centre to the keep-out centre
           (0, -0.1765) own frame, per physics step, and the player_in_goal / opponent_in_goal endings.
  speed    the trainer's env with random learner actions (held 0.2 s) and the random opponent: `--warmup` steps, then
           `--speed-steps` timed env steps -> seconds per env step and env transitions per second.
Writes <out>.json (summary) and <out>.npz.

    cd /opt/klask_sysid_newrecipe_20261118 && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/klask_rl \
      nice -n 19 taskset -c 108-111 /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sysid_newrecipe/env_checks.py \
      --config config-sprite-sysid-newrecipe --checks wall,keepout,speed --out OUT
"""

import argparse
import json
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-final")
ap.add_argument("--checks", default="wall,keepout,speed")
ap.add_argument("--num-envs", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--speed-steps", type=int, default=300)
ap.add_argument("--out", required=True)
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
BALL_R, BALL_Z = 0.007, 0.032
KO_C = (0.0, -0.1765)


def _iter(env):
    e = env
    while e is not None:
        yield e
        e = getattr(e, "env", None)


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=["device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}",
                                                          f"seed={args.seed}", f"logdir={out.parent}/logdir_{out.name}"]
                      + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    env = vec._env
    u = env.unwrapped
    n = u.num_envs
    klask, ball = u.scene["klask"], u.scene["ball"]
    pegs = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
    org = u.scene.env_origins
    tm = u.termination_manager
    hole_y = abs(float(tm.get_term_cfg("goal_scored").params["goal"][1]))
    chain = [type(e).__name__ for e in _iter(env)]
    rnd = next(w for w in _iter(env) if type(w).__name__ == "KlaskRlRandomOpponentWrapper")
    opp = {"act": None}  # None: the wrapper's own random opponent; else a (n, 2) own-frame command in [-1, 1]
    rnd_step = rnd.step

    def opp_step(actions, *a, **k):
        if opp["act"] is None:
            return rnd_step(actions, *a, **k)
        return rnd.env.step(torch.cat([actions, opp["act"]], dim=1), *a, **k)

    rnd.step = opp_step
    sub = []
    inner_update = u.scene.update

    def record_update(*a, **k):
        r = inner_update(*a, **k)
        if rec_on["on"]:
            sub.append(torch.cat([ball.data.root_pos_w[:, 0:2] - org[:, 0:2], ball.data.root_lin_vel_w[:, 0:2],
                                  klask.data.body_pos_w[:, pegs[0], 0:2] - org[:, 0:2],
                                  klask.data.body_pos_w[:, pegs[1], 0:2] - org[:, 0:2]], -1).clone())
        return r

    rec_on = {"on": False}
    u.scene.update = record_update
    drag = getattr(u, "ball_drag", None)
    summary = {"config": args.config, "overrides": list(args.overrides), "chain": chain, "num_envs": n, "hole_y": hole_y,
               "goal_model": getattr(u, "goal_model", None) is not None,
               "board_geometry": getattr(u, "board_geometry_info", None)}
    arrays = {}
    vec.reset()
    done = torch.zeros(n, dtype=torch.bool)
    drag = getattr(u, "ball_drag", None)
    summary["ball_drag"] = type(drag).__name__ if drag is not None else None
    zeros = torch.zeros(n, 2)
    checks = [c for c in args.checks.split(",") if c]

    if "wall" in checks:
        speeds = [0.15, 0.3, 0.6, 1.0]
        rows = []
        for trial in range(4):
            # env i: toward +y (even) or -y (odd); speed by (i // 2) % 4; x = +-0.08 by trial
            side = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
            v0 = torch.tensor([speeds[(i // 2) % 4] for i in range(n)])
            x0 = torch.full((n,), 0.08 if trial % 2 == 0 else -0.08)
            y0 = side * 0.15
            pose = torch.zeros(n, 7)
            pose[:, 0] = x0 + org[:, 0]
            pose[:, 1] = y0 + org[:, 1]
            pose[:, 2] = BALL_Z + org[:, 2]
            pose[:, 3] = 1.0
            vel = torch.zeros(n, 6)
            vel[:, 1] = side * v0
            vel[:, 3] = -vel[:, 1] / BALL_R
            ids = torch.arange(n)
            ball.write_root_pose_to_sim(pose, env_ids=ids)
            ball.write_root_velocity_to_sim(vel, env_ids=ids)
            if drag is not None and hasattr(drag, "reset_learned"):
                drag.reset_learned(ids)
            b0 = dict(drag.stats) if drag is not None and hasattr(drag, "stats") else None
            sub.clear()
            rec_on["on"] = True
            ended = torch.zeros(n, dtype=torch.bool)
            for _ in range(40):  # 0.8 s
                opp["act"] = zeros
                _, done = vec.step(zeros, done)
                ended |= torch.as_tensor(u.reset_buf).bool().cpu()
            rec_on["on"] = False
            S = torch.stack(sub).numpy()  # (T, n, 8)
            b1 = dict(drag.stats) if b0 is not None else None
            for i in range(n):
                s = float(side[i])
                yy = S[:, i, 1] * s
                k = int(np.argmax(yy))
                vin = float(S[max(k - 3, 0), i, 3] * s)
                after = S[k + 5:k + 25, i, 3] * s if k + 25 <= len(S) else S[k + 5:, i, 3] * s
                vout = float(-np.median(after)) if len(after) else float("nan")
                dpeg = min(float(np.hypot(S[:, i, 0] - S[:, i, 4], S[:, i, 1] - S[:, i, 5]).min()),
                           float(np.hypot(S[:, i, 0] - S[:, i, 6], S[:, i, 1] - S[:, i, 7]).min()))
                rows.append({"trial": trial, "env": i, "side": s, "v0": round(float(v0[i]), 3), "x0": float(x0[i]),
                             "stop": float(yy[k]), "face": float(yy[k] + BALL_R), "behind_hole": float(yy[k] - hole_y),
                             "v_in": vin, "v_out": vout, "e_n": vout / vin if vin > 0.01 else float("nan"),
                             "min_peg_dist": dpeg, "ended": bool(ended[i]), "reached": bool(yy[k] > 0.19)})
            if b0 is not None:
                summary.setdefault("wall_N_bounces", []).append({k: b1[k] - b0[k] for k in ("bounces", "bounces_side", "bounces_end")})
        clean = [r for r in rows if r["reached"] and not r["ended"] and r["min_peg_dist"] > 0.02]
        out_w = {}
        for s, name in ((1.0, "+y"), (-1.0, "-y")):
            slow = [r for r in clean if r["side"] == s and r["v0"] <= 0.15]
            allv = [r for r in clean if r["side"] == s]
            out_w[name] = {
                "n_clean": len(allv),
                "stop_slow_mm": 1000 * float(np.median([r["stop"] for r in slow])) if slow else None,
                "face_slow_mm": 1000 * float(np.median([r["face"] for r in slow])) if slow else None,
                "behind_hole_slow_mm": 1000 * float(np.median([r["behind_hole"] for r in slow])) if slow else None,
                "e_n_by_speed": {str(v): float(np.median([r["e_n"] for r in allv if r["v0"] == v]))
                                 for v in speeds if any(r["v0"] == v for r in allv)},
                "bounced_back": int(sum(r["v_out"] > 0.02 for r in allv)),
            }
        summary["wall"] = out_w
        summary["wall_rows_dropped"] = len(rows) - len(clean)
        arrays["wall_rows"] = np.array([[r[k] for k in ("trial", "env", "side", "v0", "stop", "face", "behind_hole", "v_in",
                                                        "v_out", "min_peg_dist")] for r in rows])
        print("WALL:", json.dumps(out_w), flush=True)
        vec.reset()
        done = torch.zeros(n, dtype=torch.bool)

    if "keepout" in checks:
        hole = torch.tensor([0.0, -hole_y])
        ko = torch.tensor(KO_C)
        res = []
        names = list(tm.active_terms)
        for rnd_i in range(2):
            vec.reset()
            done = torch.zeros(n, dtype=torch.bool)
            th = torch.deg2rad(torch.linspace(-75.0, 75.0, n) + (5.0 if rnd_i else 0.0))
            stage = hole[None] + 0.07 * torch.stack((torch.sin(th), torch.cos(th)), -1)
            th2 = th.flip(0)
            stage2 = hole[None] + 0.07 * torch.stack((torch.sin(th2), torch.cos(th2)), -1)
            ends = {k: 0 for k in ("player_in_goal", "opponent_in_goal")}
            sub.clear()
            dive_from = None
            for t in range(90):
                p1 = (klask.data.body_pos_w[:, pegs[0], 0:2] - org[:, 0:2]).cpu()
                p2 = -(klask.data.body_pos_w[:, pegs[1], 0:2] - org[:, 0:2]).cpu()  # own frame of Peg_2
                if t < 40:
                    a1 = ((stage - p1) * 12.0).clamp(-1, 1)
                    a2 = ((stage2 - p2) * 12.0).clamp(-1, 1)
                else:
                    if dive_from is None:
                        dive_from = len(sub)
                        rec_on["on"] = True
                    d1, d2 = hole[None] - p1, hole[None] - p2
                    a1 = d1 / d1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    a2 = d2 / d2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                opp["act"] = a2
                _, done = vec.step(a1, done)
                for k in ends:
                    if k in names:
                        ends[k] += int(tm.get_term(k).sum())
            rec_on["on"] = False
            S = torch.stack(sub).numpy()
            q1 = S[:, :, 4:6] - np.array(KO_C)
            q2 = -S[:, :, 6:8] - np.array(KO_C)
            d1 = np.hypot(q1[..., 0], q1[..., 1]).min(0)
            d2 = np.hypot(q2[..., 0], q2[..., 1]).min(0)
            h1 = np.hypot(S[:, :, 4] - 0.0, S[:, :, 5] + hole_y).min(0)
            h2 = np.hypot(S[:, :, 6] - 0.0, S[:, :, 7] - hole_y).min(0)
            res.append({"round": rnd_i, "min_dist_keepout_centre_peg1_mm": (1000 * d1).round(2).tolist(),
                        "min_dist_keepout_centre_peg2_mm": (1000 * d2).round(2).tolist(),
                        "min_dist_hole_centre_peg1_mm": (1000 * h1).round(2).tolist(),
                        "min_dist_hole_centre_peg2_mm": (1000 * h2).round(2).tolist(), "endings": ends})
        allmin = [v for r in res for k in ("min_dist_keepout_centre_peg1_mm", "min_dist_keepout_centre_peg2_mm") for v in r[k]]
        holemin = [v for r in res for k in ("min_dist_hole_centre_peg1_mm", "min_dist_hole_centre_peg2_mm") for v in r[k]]
        summary["keepout"] = {"radius_cfg": float(cfg.env.collision_avoidance.get("keepout_radius", 0.0)),
                              "min_peg_to_keepout_centre_mm": float(np.min(allmin)),
                              "median_closest_peg_to_keepout_centre_mm": float(np.median(allmin)),
                              "min_peg_to_hole_centre_mm": float(np.min(holemin)),
                              "dives": len(allmin),
                              "dives_closer_than_radius": int(sum(v < 1000 * float(cfg.env.collision_avoidance.get("keepout_radius", 0.0)) for v in allmin)),
                              "player_in_goal_endings": int(sum(r["endings"]["player_in_goal"] for r in res)),
                              "opponent_in_goal_endings": int(sum(r["endings"]["opponent_in_goal"] for r in res)),
                              "rounds": res}
        print("KEEPOUT:", json.dumps({k: v for k, v in summary["keepout"].items() if k != "rounds"}), flush=True)
        opp["act"] = None
        vec.reset()
        done = torch.zeros(n, dtype=torch.bool)

    if "speed" in checks:
        opp["act"] = None
        gen = torch.Generator().manual_seed(args.seed)
        act = torch.zeros(n, 2)
        ends = 0
        if drag is not None and hasattr(drag, "timing"):
            drag.timing = True
        s0 = dict(drag.stats) if drag is not None and hasattr(drag, "stats") else None
        for t in range(args.warmup + args.speed_steps):
            if t == args.warmup:
                t0 = time.perf_counter()
                if s0 is not None:
                    s0 = dict(drag.stats)
            if t % 10 == 0:
                act = torch.rand(n, 2, generator=gen) * 2 - 1
            _, done = vec.step(act, done)
            ends += int(torch.as_tensor(u.reset_buf).sum())
        dt = time.perf_counter() - t0
        summary["speed"] = {"threads": args.threads, "num_envs": n, "timed_steps": args.speed_steps,
                            "s_per_env_step": dt / args.speed_steps,
                            "transitions_per_s": n * args.speed_steps / dt, "episode_ends": ends}
        if s0 is not None:
            s1 = dict(drag.stats)
            summary["speed"]["N_learned_s_per_env_step"] = (s1["learned_s"] - s0["learned_s"]) / args.speed_steps
            summary["speed"]["N_bounces"] = s1["bounces"] - s0["bounces"]
        gm = getattr(u, "goal_model", None)
        if gm is not None:
            summary["speed"]["goal_model_passes_rim_drops"] = [int(gm.n_pass.sum()), int(gm.n_rim.sum()), int(gm.n_drop.sum())]
        print("SPEED:", json.dumps(summary["speed"]), flush=True)

    with open(str(out) + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    if arrays:
        np.savez_compressed(str(out) + ".npz", **arrays)
    print(f"saved {out}.json", flush=True)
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
