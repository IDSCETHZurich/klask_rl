"""Board geometry and material check (CPU only, 2026-10-30): link names, shapes per body, materials, self-collision,
the ball's resting height and max angular velocity, and the wall faces found by rolling the ball into each wall.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 112-127 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/inspect_board.py
"""

import argparse
import traceback


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.device = "cpu"
    launcher = AppLauncher(args)
    try:
        run()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


def run():
    import pathlib
    import sys

    import gymnasium as gym
    import torch

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "dreamer" / "r2dreamer"))  # envs.isaaclab

    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.set_num_threads(8)
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 4
    cfg.episode_length_s = 1000.0
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    env.reset()
    klask = env.scene["klask"]
    ball = env.scene["ball"]
    view = klask.root_physx_view
    print("links:", view.link_paths[0])
    print("joints:", klask.joint_names, "body names:", klask.body_names)
    shapes = []
    for p in view.link_paths[0]:
        shapes.append(klask._physics_sim_view.create_rigid_body_view(p).max_shapes)
    print("shapes per link:", shapes, "total", view.max_shapes)
    mats = view.get_material_properties()
    print("klask materials env0 (static, dynamic, restitution):")
    start = 0
    for name, n in zip(klask.body_names, shapes):
        print(f"  {name}: {mats[0, start:start + n].tolist()}")
        start += n
    print("ball material:", ball.root_physx_view.get_material_properties()[0].tolist(),
          "mass", ball.root_physx_view.get_masses()[0].tolist(), "inertia", ball.root_physx_view.get_inertias()[0].tolist())
    # USD attributes
    import omni.usd
    from pxr import UsdPhysics  # noqa: F401

    stage = omni.usd.get_context().get_stage()
    for path in ("/World/envs/env_0/Ball", "/World/envs/env_0/Klask"):
        prim = stage.GetPrimAtPath(path)
        for a in prim.GetAttributes():
            n = a.GetName()
            if any(k in n for k in ("Damping", "AngularVelocity", "SelfCollision", "maxLinear", "Velocity", "Offset")):
                print(f"  {path} {n} = {a.Get()}")
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if p.startswith("/World/envs/env_0/Klask") and prim.HasAttribute("physxArticulation:enabledSelfCollisions"):
            print("  self collisions", p, prim.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
    # Body positions
    pos = klask.data.body_pos_w[0] - env.scene.env_origins[0]
    for name, p in zip(klask.body_names, pos.tolist()):
        print(f"  body {name}: {[round(v, 4) for v in p]}")
    # Settle the ball, then roll it into each wall and record its extreme centre position
    zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    jp = klask.data.joint_pos.clone()
    names = klask.joint_names
    jp[:, names.index("slider_to_peg_1")] = 0.155
    jp[:, names.index("ground_to_slider_1")] = -0.205
    jp[:, names.index("slider_to_peg_2")] = -0.155
    jp[:, names.index("ground_to_slider_2")] = 0.205
    klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    origins = env.scene.env_origins
    starts = torch.tensor([[0.05, 0.0], [-0.05, 0.0], [-0.08, 0.08], [0.08, -0.08]])
    vels = torch.tensor([[0.6, 0.0], [-0.6, 0.0], [0.0, 0.6], [0.0, -0.6]])
    state = ball.data.default_root_state.clone()
    state[:, 0:2] = starts + origins[:, :2]
    state[:, 2] = 0.032 + origins[:, 2]
    state[:, 7:9] = vels
    state[:, 9:] = 0.0
    ball.write_root_state_to_sim(state)
    ext = torch.zeros(4)
    for t in range(40):
        env.step(zero)
        rel = ball.data.root_pos_w[:, :2] - origins[:, :2]
        ext = torch.maximum(ext, torch.stack([rel[0, 0], -rel[1, 0], rel[2, 1], -rel[3, 1]]))
        if t in (0, 5, 39):
            print(f"t={t} ball z {(ball.data.root_pos_w[:, 2] - origins[:, 2]).tolist()} rel {rel.tolist()}")
    print("max ball centre: +x %.4f, -x %.4f, +y %.4f, -y %.4f" % tuple(ext.tolist()))
    # Max angular velocity: spin the ball fast and read it back
    state = ball.data.default_root_state.clone()
    state[:, 0:3] = origins + torch.tensor([0.0, 0.05, 0.032])
    state[:, 7:10] = 0.0
    state[:, 10:13] = torch.tensor([300.0, 0.0, 0.0])
    ball.write_root_state_to_sim(state)
    env.step(zero)
    print("ang vel after spinning at 300 rad/s:", ball.data.root_ang_vel_w[0].tolist(), "lin", ball.data.root_lin_vel_w[0].tolist())
    env.close()


if __name__ == "__main__":
    main()
