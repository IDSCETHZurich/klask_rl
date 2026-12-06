"""Sys-ID Level 1 (2026-10-30): what the sim ball is (mass, inertia, spin cap, damping, materials and their combine
modes) and how it slides and rolls when launched without spin. CPU only.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl taskset -c 80-95 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sysid_level1/probe_ball.py [--max-ang 1000] [--ground-mu 0.2]
"""

import argparse
import traceback


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-ang", type=float, default=None, help="ball max angular velocity [rad/s] (None: as built)")
    parser.add_argument("--ground-mu", type=float, default=None, help="Ground material friction (static = dynamic)")
    parser.add_argument("--ball-e", type=float, default=None, help="ball restitution")
    parser.add_argument("--ball-combine", default=None, help="ball restitution combine mode")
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


def run(args):
    import math
    import pathlib
    import sys

    import gymnasium as gym
    import numpy as np
    import torch

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.set_num_threads(8)
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 6
    cfg.decimation = 1
    cfg.episode_length_s = 1000.0
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)  # as training (no domain_randomization block -> all None)
    if args.max_ang is not None:
        cfg.scene.ball.spawn.rigid_props.max_angular_velocity = math.degrees(args.max_ang)
    if args.ball_e is not None:
        cfg.scene.ball.spawn.physics_material.restitution = args.ball_e
    if args.ball_combine is not None:
        cfg.scene.ball.spawn.physics_material.restitution_combine_mode = args.ball_combine
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    env.reset()
    klask, ball = env.scene["klask"], env.scene["ball"]
    print("physics dt", env.physics_dt, "step dt", env.step_dt)
    print("ball material (static, dynamic, restitution):", ball.root_physx_view.get_material_properties()[0].tolist())
    print("ball mass", ball.root_physx_view.get_masses()[0].tolist(), "inertia", ball.root_physx_view.get_inertias()[0].tolist(),
          "solid sphere 2/5 m r^2 =", 0.4 * float(ball.root_physx_view.get_masses()[0]) * 0.007 ** 2)
    mats = klask.root_physx_view.get_material_properties()
    per_body = [klask._physics_sim_view.create_rigid_body_view(p).max_shapes for p in klask.root_physx_view.link_paths[0]]
    s = 0
    for name, n in zip(klask.body_names, per_body):
        print(f"  klask {name}: {n} shapes, materials {mats[0, s:s + n].tolist()}")
        s += n
    import omni.usd
    from pxr import Usd, UsdShade

    stage = omni.usd.get_context().get_stage()
    ballp = stage.GetPrimAtPath("/World/envs/env_0/Ball")
    for prim in Usd.PrimRange(ballp):
        for a in prim.GetAttributes():
            n = a.GetName()
            if any(k in n.lower() for k in ("damping", "angularvelocity", "maxlinear", "sleep", "stabil", "ccd", "contactoffset",
                                             "restoffset", "solver", "depenetration")):
                print(f"  {prim.GetPath()} {n} = {a.Get()}")
    seen = set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0")):
        b = UsdShade.MaterialBindingAPI(prim)
        for purpose in ("physics", ""):
            try:
                mat = b.GetDirectBinding(materialPurpose=purpose).GetMaterial()
            except Exception:  # noqa: BLE001
                continue
            if not mat:
                continue
            mp = mat.GetPrim()
            attrs = {a.GetName(): a.Get() for a in mp.GetAttributes() if "physx" in a.GetName() or "physics:" in a.GetName()}
            if attrs:
                key = (str(prim.GetPath()), str(mp.GetPath()))
                if key in seen:
                    continue
                seen.add(key)
                print(f"  binding {prim.GetPath()} -> {mp.GetPath()} ({purpose or 'all'}): {attrs}")

    if args.ground_mu is not None:
        sf.set_board_material(env, torch.arange(env.num_envs), "Ground", None, args.ground_mu, args.ground_mu)
        print("Ground set to", args.ground_mu, "->", klask.root_physx_view.get_material_properties()[0, sf._shape_ids(klask, "Ground")].tolist())

    # park the pegs, launch the ball without spin at several speeds along +x from x = -0.13 (0.26 m of free run)
    names = klask.joint_names
    jp = klask.data.joint_pos.clone()
    for j, val in {"slider_to_peg_1": 0.155, "ground_to_slider_1": -0.205, "slider_to_peg_2": -0.155,
                   "ground_to_slider_2": 0.205}.items():
        jp[:, names.index(j)] = val
    klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    speeds = torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0, 1.5])
    origins = env.scene.env_origins
    st = ball.data.default_root_state.clone()
    st[:, 0] = -0.14 + origins[:, 0]
    st[:, 1] = 0.0 + origins[:, 1]
    st[:, 2] = sf.BALL_Z + origins[:, 2]
    st[:, 7:13] = 0.0
    st[:, 7] = speeds
    ball.write_root_state_to_sim(st)
    zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    T = 400
    V, W, P = [], [], []
    for _ in range(T):
        env.step(zero)
        V.append(ball.data.root_lin_vel_w.clone())
        W.append(ball.data.root_ang_vel_w.clone())
        P.append((ball.data.root_pos_w - origins).clone())
    V, W, P = torch.stack(V).numpy(), torch.stack(W).numpy(), torch.stack(P).numpy()
    dt = env.step_dt
    for i, v0 in enumerate(speeds.tolist()):
        vx = V[:, i, 0]
        wr = W[:, i, 1] * 0.007  # rolling along +x: v = omega_y * r
        slip = vx - wr
        k_roll = int(np.argmax(np.abs(slip) < 0.01)) if np.any(np.abs(slip) < 0.01) else None
        near_wall = np.where(P[:, i, 0] > 0.16 - 0.007 - 0.01)[0]
        kend = int(near_wall[0]) if len(near_wall) else T
        msg = f"v0 {v0:.2f}: z {P[0, i, 2]:.4f}-{P[:kend, i, 2].max():.4f}"
        if k_roll is not None and k_roll < kend:
            a_slide = (v0 - vx[k_roll]) / (k_roll * dt) if k_roll > 0 else float("nan")
            k2 = min(kend - 1, k_roll + 150)
            b_roll = (vx[k_roll] - vx[k2]) / ((k2 - k_roll) * dt) if k2 > k_roll else float("nan")
            msg += (f", rolls after {k_roll * dt * 1e3:.0f} ms at {vx[k_roll]:.3f} m/s (x{vx[k_roll] / v0:.3f}), sliding decel "
                    f"{a_slide:.2f} m/s^2, then {b_roll:.3f} m/s^2 over {(k2 - k_roll) * dt * 1e3:.0f} ms")
        else:
            k2 = min(kend - 1, 100)
            msg += (f", never rolls before the wall ({kend * dt * 1e3:.0f} ms); decel {(v0 - vx[k2]) / (k2 * dt):.2f} m/s^2, "
                    f"spin*r at end {wr[k2]:.3f} (|omega| max {np.abs(W[:kend, i, 1]).max():.1f} rad/s)")
        print(msg, flush=True)
    env.close()


if __name__ == "__main__":
    main()
