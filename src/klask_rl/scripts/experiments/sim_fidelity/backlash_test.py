"""Magnet-peg backlash in the sim, the rig's backlash test repeated (CPU only, 2026-10-30).

MagnetBacklashWrapper on the bare env (no actuator network: the magnet velocity is commanded directly, as the rig's
test drove the arm); the peg = the simulated Peg_1/Peg_2 body, the magnet = the wrapper's virtual magnet. d is fixed per
run (--d, default the configured mean 3.5 mm) so the numbers compare with the rig's.
  1. slow triangle waves (+-1, 2, 5, 10 mm at 10 mm/s) on x and on y: magnet travel lost per stroke before the peg moves
     (rig: ~6-7 mm);
  2. sweeps at 0.02-0.5 m/s over 8 cm with 10 m/s^2 reversals, x and y: the peg's trail behind the magnet at constant
     speed (rig: constant 3.0-3.4 mm x / 3.9-4.0 mm y, no speed term).
Also checks that the joint positions are the peg's board-frame position and the observation patch (own peg = magnet,
the opponent in its 180-degree-turned frame).

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 112-127 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/backlash_test.py
"""

import argparse
import pathlib
import sys
import traceback

import numpy as np

DT = 0.02


def main():
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, default=0.0035)
    ap.add_argument("--out", type=pathlib.Path, default=None)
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


def triangle(amp, speed):
    """Velocity sequence of a triangle wave +-amp at speed (3 full periods, starting at 0 going +)."""
    n = max(1, int(round(amp / speed / DT)))
    seg = [speed] * n + [-speed] * (2 * n) + [speed] * n
    return np.array(seg * 3)


def sweep(speed, length=0.08, acc=10.0):
    """Trapezoid back-and-forth sweep over `length` at `speed` with `acc` reversals (2 round trips)."""
    v, out, pos, direction = 0.0, [], 0.0, 1.0
    for _ in range(4):
        target = length if direction > 0 else 0.0
        while True:
            remaining = (target - pos) * direction
            brake = v * v / (2 * acc)
            if remaining <= brake + 1e-9:
                v = max(0.0, v - acc * DT)
            else:
                v = min(speed, v + acc * DT)
            pos += direction * v * DT
            out.append(direction * v)
            if remaining <= 1e-4 or (v == 0.0 and remaining <= brake + 1e-9):
                break
        direction = -direction
        v = 0.0
    return np.array(out)


def run(args):
    import gymnasium as gym
    import torch

    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg
    from klask_rl.tasks.manager_based.klask_rl.wrappers import MagnetBacklashWrapper

    torch.set_num_threads(4)
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 2
    cfg.episode_length_s = 10000.0
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)
    base = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg)
    env = MagnetBacklashWrapper(base, d_range=(args.d, args.d))
    u = base.unwrapped
    klask, ball = u.scene["klask"], u.scene["ball"]
    origins = u.scene.env_origins
    obs, _ = env.reset()
    b1, b2 = klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]

    def body(k):
        return (klask.data.body_pos_w[:, b1 if k == 0 else b2, 0:2] - origins[:, 0:2]).clone()

    # park the ball away from the pegs
    st = ball.data.default_root_state.clone()
    st[:, 0:3] = origins + torch.tensor([0.15, 0.0, 0.032])
    st[:, 7:] = 0.0
    ball.write_root_state_to_sim(st)
    # joint <-> body check and the observation patch
    jp = env.peg_positions()
    print("joints (p1x, p1y, p2x, p2y):", jp[0].tolist())
    print("bodies Peg_1, Peg_2:", body(0)[0].tolist(), body(1)[0].tolist())
    print("obs policy[0:4] (= magnet 1):", obs["policy"][0, 0:4].tolist(), " obs opponent[0:4] (= magnet 2 turned):",
          obs["opponent"][0, 0:4].tolist(), " magnet:", env.magnet[0].tolist())

    def drive(k, axis, vel_seq, start):
        """Put peg k at `start` (magnet under it), then command the magnet velocity on `axis`; returns magnet, peg (T, 2)."""
        q = klask.data.joint_pos.clone()
        names = klask.joint_names
        q[:, names.index(f"slider_to_peg_{k + 1}")] = start[0]
        q[:, names.index(f"ground_to_slider_{k + 1}")] = start[1]
        klask.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.step(torch.zeros(2, 4))
        env._reset_ids(torch.arange(2))
        M, P = [], []
        for v in vel_seq:
            a = torch.zeros(2, 4)
            a[:, 2 * k + axis] = float(v)
            env.step(a)
            M.append(env.magnet[0, 2 * k:2 * k + 2].clone().numpy())
            P.append(body(k)[0].numpy())
        return np.array(M), np.array(P)

    print("\n1. slow triangle waves at 10 mm/s (rig: ~6-7 mm of magnet travel lost per stroke):")
    for axis, name in ((0, "x"), (1, "y")):
        for amp in (0.001, 0.002, 0.005, 0.010):
            M, P = drive(0, axis, triangle(amp, 0.01), (0.0, -0.11))
            m, p = M[:, axis], P[:, axis]
            # strokes after the first: peak-to-peak of the magnet vs the peg over the last two periods
            half = len(m) // 3
            m_pp, p_pp = np.ptp(m[half:]), np.ptp(p[half:])
            print(f"   {name} +-{amp * 1000:4.1f} mm: magnet stroke {m_pp * 1000:5.2f} mm, peg stroke {p_pp * 1000:5.2f} mm, "
                  f"lost {(m_pp - p_pp) * 1000:5.2f} mm")
    print("\n2. sweeps over 8 cm with 10 m/s^2 reversals (rig: constant trail 3.0-3.4 mm x / 3.9-4.0 mm y):")
    rows = []
    for axis, name, start in ((0, "x", (-0.04, -0.11)), (1, "y", (0.0, -0.15))):
        for speed in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            seq = sweep(speed)
            M, P = drive(0, axis, seq, start)
            gap = np.abs(M[:, axis] - P[:, axis])
            cruise = np.abs(np.abs(seq) - speed) < 1e-6
            cruise[:5] = False
            trail = gap[cruise]
            rows.append((name, speed, float(np.median(trail)) * 1000, float(trail.min()) * 1000, float(trail.max()) * 1000))
            print(f"   {name} {speed:4.2f} m/s: trail at constant speed median {rows[-1][2]:.2f} mm (min {rows[-1][3]:.2f}, "
                  f"max {rows[-1][4]:.2f}), {cruise.sum()} steps")
    # peg 2 sanity: same behaviour in the other half
    M, P = drive(1, 0, sweep(0.2), (-0.04, 0.11))
    seq = sweep(0.2)
    cruise = np.abs(np.abs(seq) - 0.2) < 1e-6
    cruise[:5] = False
    print(f"   peg 2 x 0.20 m/s: trail median {np.median(np.abs(M[:, 0] - P[:, 0])[cruise]) * 1000:.2f} mm")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, sweeps=np.array([r[1:] for r in rows]), axes=np.array([r[0] for r in rows]))
    env.close()


if __name__ == "__main__":
    main()
