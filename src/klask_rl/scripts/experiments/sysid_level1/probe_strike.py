"""Sys-ID Level 1 (2026-10-30): a 1 ms trace of one sim peg strike (why the launch ratio exceeds 1 + e). CPU only.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl taskset -c 80-95 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sysid_level1/probe_strike.py --config <cfg> --peg-e 0.0
"""

import argparse
import pathlib
import sys
import traceback


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--peg-e", type=float, default=0.0)
    p.add_argument("--speed", type=float, default=0.6)
    p.add_argument("--ball-depen", type=float, default=None, help="ball max depenetration velocity [m/s]")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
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
    import yaml

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.set_num_threads(2)
    block = yaml.safe_load(pathlib.Path(args.config).read_text())["env"]["ball_physics"]
    for k in ("wall_restitution_spread", "sliding_friction_spread", "rolling_decel_spread"):
        block[k] = 0.0
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 1e5
    cfg.observations.image = None
    cfg.observations.opponent_image = None
    for name in list(vars(cfg.terminations)):
        setattr(cfg.terminations, name, None)
    for name in ("add_ball_mass", "randomize_material_ball", "randomize_material_board", "randomize_material_peg",
                 "randomize_actuator_x", "randomize_actuator_y"):
        setattr(cfg.events, name, None)
    if args.ball_depen is not None:
        cfg.scene.ball.spawn.rigid_props.max_depenetration_velocity = args.ball_depen
    sf.apply_sim_fidelity_cfg(cfg, {"ball_physics": block})
    env = gym.make("Klask-Rl-Dreamer-Sprite-v0", cfg=cfg).unwrapped
    env.reset()
    klask, ball = env.scene["klask"], env.scene["ball"]
    sf.set_peg_restitution(env, torch.arange(1), args.peg_e, args.peg_e)
    o = env.scene.env_origins
    names = klask.joint_names
    jids = [names.index(j) for j in ("slider_to_peg_1", "ground_to_slider_1", "slider_to_peg_2", "ground_to_slider_2")]
    jp = klask.data.joint_pos.clone()
    jp[:, jids[0]], jp[:, jids[1]], jp[:, jids[2]], jp[:, jids[3]] = 0.0, -0.20, 0.15, 0.20
    klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    st = ball.data.default_root_state.clone()
    st[:, 0:3] = o + torch.tensor([0.0, -0.085, sf.BALL_Z])
    st[:, 7:13] = 0.0
    ball.write_root_state_to_sim(st)
    peg_body = klask.find_bodies(["Peg_1"])[0][0]
    dt = env.physics_dt
    v = 0.0
    printing = 0
    for k in range(900):
        y = float(klask.data.joint_pos[0, jids[1]])
        if k >= 200:
            v = min(v + 10 * dt, args.speed) if y < -0.05 else max(v - 10 * dt, 0.0)
        tgt = torch.zeros(1, 4)
        tgt[0, 1] = v
        klask.set_joint_velocity_target(tgt, joint_ids=jids)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt)
        bp = (ball.data.root_pos_w[0] - o[0]).tolist()
        bv = ball.data.root_lin_vel_w[0].tolist()
        bw = ball.data.root_ang_vel_w[0].tolist()
        pp = (klask.data.body_pos_w[0, peg_body] - o[0]).tolist()
        d = ((bp[0] - pp[0]) ** 2 + (bp[1] - pp[1]) ** 2) ** 0.5
        if d < 0.0165 and printing == 0:
            printing = 1
            print(f"peg body z {pp[2]:.4f}; centre distance at first approach {d * 1000:.2f} mm", flush=True)
        if printing and printing < 40:
            printing += 1
            print(f"t {k - 200:4d} ms peg vy {float(klask.data.joint_vel[0, jids[1]]):.3f} y {pp[1]:.4f} | ball y {bp[1]:.4f} "
                  f"z {bp[2]:.5f} v ({bv[0]:+.3f} {bv[1]:+.3f} {bv[2]:+.3f}) w*r ({bw[0] * 0.007:+.3f} {bw[1] * 0.007:+.3f}) "
                  f"gap {(d - 0.0145) * 1000:+.2f} mm", flush=True)
    env.close()


if __name__ == "__main__":
    main()
