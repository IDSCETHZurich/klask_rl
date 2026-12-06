"""The sim's end-wall bounce near Peg_1's hole (2026-11-16, CPU): shots at the -y end wall 70 mm to the side of the
hole (no hole effect), speeds 0.3-2.4 m/s, angles 0/30/60 deg, 8 repeats (per-game wall restitution draws). The ball
state is recorded at every physics step (hook on scene.update). Writes <out>.npz: per trial the path for 0.4 s.
Same env as goal_shots.py (config-sprite-final, goal model off)."""

import argparse
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--num-envs", type=int, default=96)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=8)
args, _ = ap.parse_known_args()
ROOT = pathlib.Path(args.code_root).resolve()
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402


class _Cpu(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _Cpu


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
    out = pathlib.Path(args.out)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name="config-sprite-final", overrides=[
            "device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}", "seed=0", f"logdir={out.parent}/logdir_wall",
            "++env.ball_stall.enable=false", "++env.random_episode_length.enable=false", "++env.episode_length_s=10000"])
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    u = vec._env.unwrapped
    n = u.num_envs
    ball = u.scene["ball"]
    org = u.scene.env_origins
    goal = u.termination_manager.get_term_cfg("goal_conceded").params["goal"]
    trials = []
    for th in (0.0, 30.0, 60.0):
        for v in (0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4):
            for _ in range(8):
                trials.append((th, v))
    sub = []
    inner = u.scene.update

    def rec(*a, **k):
        r = inner(*a, **k)
        sub.append(torch.cat([ball.data.root_pos_w[:, 0:2] - org[:, 0:2], ball.data.root_lin_vel_w[:, 0:2]], -1).clone())
        return r

    u.scene.update = rec
    vec.reset()
    done = torch.zeros(n, dtype=torch.bool)
    act = torch.zeros(n, 2)
    paths, meta = [], []
    for w in range(0, len(trials), n):
        tt = trials[w:w + n]
        m = len(tt)
        pose = torch.zeros(n, 7); vel = torch.zeros(n, 6)
        for i in range(n):
            th, v = tt[i] if i < m else (0.0, 0.0)
            side = 1.0 if i % 2 == 0 else -1.0
            # hole frame u = -y (toward the -y end wall); start 30 mm before the wall-contact line, 70 mm to the side
            d = np.array([np.cos(np.radians(th)), side * np.sin(np.radians(th))])
            ucontact = 0.0264
            start_u = ucontact - 0.030
            start_w = side * 0.070 - d[1] / max(d[0], 1e-6) * 0.030
            pose[i, 0] = goal[0] + start_w
            pose[i, 1] = goal[1] - start_u
            vel[i, 0] = v * d[1]
            vel[i, 1] = -v * d[0]
        pose[:, 0:3] += org[:, 0:3]
        pose[:, 2] += 0.032
        pose[:, 3] = 1.0
        vel[:, 3] = -vel[:, 1] / 0.007
        vel[:, 4] = vel[:, 0] / 0.007
        ball.write_root_pose_to_sim(pose)
        ball.write_root_velocity_to_sim(vel)
        sub.clear()
        for _ in range(20):
            _, done = vec.step(act, done)
        S = torch.stack(sub).numpy()  # (400, n, 4)
        for i in range(m):
            paths.append(S[:, i]); meta.append(tt[i])
        print(f"window {w // n + 1}: {len(paths)} trials", flush=True)
    np.savez_compressed(str(out) + ".npz", paths=np.array(paths), theta=np.array([x[0] for x in meta]),
                        v=np.array([x[1] for x in meta]), hole=np.array(goal[:2]))
    vec._env.close()


if __name__ == "__main__":
    import os
    import traceback

    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
