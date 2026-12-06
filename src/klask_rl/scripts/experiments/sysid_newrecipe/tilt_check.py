"""Table tilt check in the TRAINING env (2026-11-18, CPU): a ball put down at rest on a tilted board.

Every env gets the same fixed tilt (run with ++env.table_tilt.max_deg=0.0 and ++env.table_tilt.mean_deg=[roll,pitch]).
Pegs held still (zero commands, corner-kick start), the ball put at rest at (x_i, y0), 16 positions across x; per
physics step ball record for --seconds; the downhill acceleration from a quadratic fit over [0.1, end] s. Expected for a
rolling ball: (5/7) g sin(tilt) - rolling resistance (+ the learned model's own speed terms when N is on).
With --biscuits: the free biscuits on their marks, positions per env step (env.biscuit_sim.core.p); expected to stay
unless g sin(tilt) > mu_s g, then to slide at g sin(tilt) - mu_k g.
Writes <out>.json.
"""

import argparse
import json
import math
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-final")
ap.add_argument("--num-envs", type=int, default=16)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--seconds", type=float, default=1.0)
ap.add_argument("--y0", type=float, default=-0.10)
ap.add_argument("--x-span", type=float, default=0.06)
ap.add_argument("--x0", type=float, default=0.0)
ap.add_argument("--biscuits", action="store_true")
ap.add_argument("--sweep", default="", help="comma list of pitch angles (deg), one per env (overrides the drawn tilt)")
ap.add_argument("--out", required=True)
ap.add_argument("--overrides", nargs="*", default=[])
args, _ = ap.parse_known_args()

ROOT = pathlib.Path(args.code_root).resolve()
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper
BALL_R, BALL_Z, G = 0.007, 0.032, 9.81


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
    torch.manual_seed(0)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=["device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}",
                                                          "seed=0", f"logdir={out.parent}/logdir_{out.name}"] + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    env = vec._env
    u = env.unwrapped
    n = u.num_envs
    ball = u.scene["ball"]
    org = u.scene.env_origins
    rnd = next(w for w in _iter(env) if type(w).__name__ == "KlaskRlRandomOpponentWrapper")
    zeros = torch.zeros(n, 2)
    rnd.step = lambda actions, *a, **k: rnd.env.step(torch.cat([actions, zeros], dim=1), *a, **k)
    sub, on = [], {"on": False}
    inner_update = u.scene.update

    def record_update(*a, **k):
        r = inner_update(*a, **k)
        if on["on"]:
            sub.append(torch.cat([ball.data.root_pos_w[:, 0:2] - org[:, 0:2], ball.data.root_lin_vel_w[:, 0:2]], -1).clone())
        return r

    u.scene.update = record_update
    vec.reset()
    done = torch.zeros(n, dtype=torch.bool)
    tilt = getattr(u, "table_tilt_acc", None)
    drag = getattr(u, "ball_drag", None)
    res = {"config": args.config, "overrides": args.overrides, "ball_drag": type(drag).__name__ if drag is not None else None,
           "tilt_acc": None if tilt is None else tilt[0].tolist(),
           "tilt_deg": None if tilt is None else u.table_tilt_deg[0].tolist(),
           "rolling_decel_env0": None if drag is None else float(drag.decel[0, 0] * drag.scale[0])}
    sweep = [float(v) for v in args.sweep.split(",")] if args.sweep else None
    if sweep is not None:  # one pitch per env (the reset event's draw is replaced until the next reset)
        if tilt is None or len(sweep) != n:
            raise SystemExit("--sweep needs env.table_tilt on and one angle per env")
        deg = torch.tensor(sweep)
        u.table_tilt_deg[:] = torch.stack([torch.zeros(n), deg], -1)
        u.table_tilt_acc[:] = G * torch.sin(torch.deg2rad(u.table_tilt_deg))
    xs = args.x0 + torch.linspace(-args.x_span, args.x_span, n)
    pose = torch.zeros(n, 7)
    pose[:, 0] = xs + org[:, 0]
    pose[:, 1] = args.y0 + org[:, 1]
    pose[:, 2] = BALL_Z + org[:, 2]
    pose[:, 3] = 1.0
    ids = torch.arange(n)
    ball.write_root_pose_to_sim(pose, env_ids=ids)
    ball.write_root_velocity_to_sim(torch.zeros(n, 6), env_ids=ids)
    if drag is not None and hasattr(drag, "reset_learned"):
        drag.reset_learned(ids)
    bs = getattr(u, "biscuit_sim", None)
    bp0 = bs.core.p.clone() if bs is not None else None
    steps = int(round(args.seconds / u.step_dt))
    ended = torch.zeros(n, dtype=torch.bool)
    on["on"] = True
    for _ in range(steps):
        _, done = vec.step(zeros, done)
        ended |= torch.as_tensor(u.reset_buf).bool().cpu()
    on["on"] = False
    S = torch.stack(sub).numpy()  # (T, n, 4)
    T = np.arange(len(S)) * u.physics_dt
    m = T >= 0.1
    acc = []
    for i in range(n):
        if bool(ended[i]):
            continue
        A = np.c_[np.ones(m.sum()), T[m], 0.5 * T[m] ** 2]
        cx, *_ = np.linalg.lstsq(A, S[m, i, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, S[m, i, 1], rcond=None)
        acc.append((cx[2], cy[2], float(np.hypot(S[-1, i, 0] - S[0, i, 0], S[-1, i, 1] - S[0, i, 1]))))
    if sweep is not None:
        res["sweep"] = [{"pitch_deg": sweep[i], "rolling_pull": (5 / 7) * G * math.sin(math.radians(sweep[i])),
                         "moved_mm": float(1000 * np.hypot(S[-1, i, 0] - S[0, i, 0], S[-1, i, 1] - S[0, i, 1])),
                         "v_end": float(np.hypot(S[-1, i, 2], S[-1, i, 3])), "ended": bool(ended[i])} for i in range(n)]
    acc = np.array(acc).reshape(-1, 3)
    res["ball"] = {} if not len(acc) else {"envs": int(len(acc)), "acc_x_median": float(np.median(acc[:, 0])), "acc_y_median": float(np.median(acc[:, 1])),
                   "acc_y_range": [float(acc[:, 1].min()), float(acc[:, 1].max())],
                   "moved_mm_median": float(1000 * np.median(acc[:, 2])), "speed_end_median": float(np.median(np.hypot(S[-1, :, 2], S[-1, :, 3])))}
    if tilt is not None:
        a_in = float(np.hypot(*tilt[0].tolist()))
        res["expected_rolling_gain"] = (5.0 / 7.0) * a_in
    if bs is not None:
        core = bs.core
        act = core.active.cpu().numpy()
        d = (core.p - bp0).cpu().numpy()  # (n, K, 2)
        free = (core.mode == 0).cpu().numpy()
        moved = np.hypot(d[..., 0], d[..., 1])[act & free.any(1)[:]] if act.any() else np.zeros(0)
        res["biscuits"] = {"games_with_biscuits": int(act.sum()), "free_moved_mm_median": float(1000 * np.median(moved)) if moved.size else None,
                           "free_moved_mm_max": float(1000 * moved.max()) if moved.size else None,
                           "mean_disp_mm_xy": (1000 * d[act].reshape(-1, 2).mean(0)).tolist() if act.any() else None,
                           "expected_slide_acc": (G * math.sin(math.radians(max(abs(v) for v in res["tilt_deg"]))) - core.mu_k * G)
                           if tilt is not None else None, "mu_s_g": core.mu_s * G}
    print("TILT:", json.dumps(res), flush=True)
    json.dump(res, open(str(out) + ".json", "w"), indent=1)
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
