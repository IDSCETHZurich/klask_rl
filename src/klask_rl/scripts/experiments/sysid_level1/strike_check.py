"""Sys-ID Level 1 (2026-10-30): the rig's peg-ball strike test, in the sim (CPU only).

Rig (rig-test docs/matias/analysis/strikes2.py, bag ..._122740_..., 15 strikes): a resting ball is struck along the
table by the robot peg (10 m/s^2 to 0.2/0.4/0.6/0.8/1.0 m/s); from the raw ~110 Hz ball detections: launch speed /
peg speed, and a piecewise slide-then-roll fit along the launch direction,
    s(t) = s0 + v0 t - a/2 t^2 (t < tr),  then rolling at vr = v0 - a tr with deceleration b,
over the frames until the ball is 25 mm from a wall (max 0.4 s), tr on a 1 ms grid.
Here: the same strikes in the sim. Peg 1 is driven along +y by its joint velocity target (10 m/s^2 ramp to the strike
speed, held, braked after y = -0.05), the ball rests at (0, -0.085). The ball is sampled every 9 ms (the camera) and
analysed with the rig's own functions: contact frame = first frame the ball is > 3 mm from rest, launch velocity = line
fit to 4 frames from there, ratio = launch speed / peg speed at contact, slide_roll() as in strikes2.py.
Ball physics from a config's env.ball_physics block (through apply_sim_fidelity_cfg, spreads 0), or the old sim (no
block). ``--peg-e`` sets the ball-peg restitution per run (needs peg_restitution in the block; else the sim's 0.75).

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl taskset -c 80-95 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sysid_level1/strike_check.py \
      --config scripts/dreamer/config-sprite-r2-ft-s2r12b-dynbp.yaml --peg-e 0.25 0.48 0.9 --out strikes_s2r12b.json
"""

import argparse
import json
import pathlib
import sys
import traceback

import numpy as np

SPEEDS = (0.2, 0.4, 0.6, 0.8, 1.0)
CAM_DT = 0.009  # ~110 Hz


def slide_roll(tt, s):
    """strikes2.py's fit (copied verbatim in substance)."""
    best = None
    for tr in np.arange(0.0, min(0.3, tt[-1] - 0.03), 0.001):
        A = np.c_[np.ones_like(tt), tt, -0.5 * np.minimum(tt, tr) ** 2 - tr * np.maximum(tt - tr, 0),
                  -0.5 * np.maximum(tt - tr, 0) ** 2]
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        r = np.sum((A @ coef - s) ** 2)
        if best is None or r < best[0]:
            best = (r, tr, coef)
    r, tr, (s0, v0, a, b) = best
    return dict(v0=float(v0), a=float(a), tr=float(tr), vr=float(v0 - a * tr), b=float(b), rms_mm=float(np.sqrt(r / len(s)) * 1e3))


def analyse(t, P, peg_v, faces):
    """t (T,), P (T, 2) ball at camera frames; peg_v (T,) peg speed; faces (x_lo, x_hi, y_lo, y_hi) ball-centre limits."""
    rest = P[0]
    moved = np.where(np.linalg.norm(P - rest, axis=1) > 0.003)[0]
    if not len(moved):
        return None
    c = moved[0]
    T4 = t[c:c + 4] - t[c]
    V0 = np.array([np.polyfit(T4, P[c:c + 4, j], 1)[0] for j in (0, 1)])
    end = c
    while end + 1 < len(t) and t[end + 1] - t[c] < 0.4:
        bx, by = P[end + 1]
        if bx < faces[0] + 0.025 or bx > faces[1] - 0.025 or by < faces[2] + 0.025 or by > faces[3] - 0.025:
            break
        end += 1
    u = V0 / np.linalg.norm(V0)
    tt = t[c:end + 1] - t[c]
    s = (P[c:end + 1] - P[c]) @ u
    fit = slide_roll(tt, s) if len(tt) > 12 else None
    return dict(v_peg=float(peg_v[c]), v0=float(np.linalg.norm(V0)), ratio=float(np.linalg.norm(V0) / peg_v[c]),
                flight_s=float(tt[-1]), fit=fit)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="training config whose env.ball_physics block is used (none = old sim)")
    parser.add_argument("--peg-e", type=float, nargs="*", default=[], help="ball-peg restitutions (one run set each)")
    parser.add_argument("--threads", type=int, default=8)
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


def run(args):
    import gymnasium as gym
    import torch
    import yaml

    root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "dreamer" / "r2dreamer"))
    import klask_rl.tasks  # noqa: F401
    from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf
    from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import KlaskRlDreamerSpriteEnvCfg

    torch.set_num_threads(args.threads)
    block = None
    if args.config:
        block = yaml.safe_load(pathlib.Path(args.config).read_text())["env"]["ball_physics"]
        for k in ("wall_restitution_spread", "decel_spread", "sliding_friction_spread", "rolling_decel_spread"):
            if k in block:
                block[k] = 0.0
    pe = list(args.peg_e) or [None]
    if any(e is not None for e in pe) and (block is None or block.get("peg_restitution") is None):
        raise ValueError("--peg-e needs a config block with peg_restitution")
    runs = [(e, v) for e in pe for v in SPEEDS]
    N = len(runs)
    cfg = KlaskRlDreamerSpriteEnvCfg()
    cfg.sim.device = "cpu"
    cfg.scene.num_envs = N
    cfg.episode_length_s = 1e5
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
    origins = env.scene.env_origins
    if any(e is not None for e in pe):
        e = torch.tensor([float(r[0]) for r in runs])
        sf.set_peg_restitution(env, torch.arange(N), e, e)
    mats = klask.root_physx_view.get_material_properties()
    peg_shape = sf._shape_ids(klask, "Peg_1")[0]
    print("ball material", sf.ball_material(env, [0]).tolist(), "| peg 1 restitution per env",
          mats[:, peg_shape, 2].tolist(), flush=True)
    names = klask.joint_names
    jx1, jy1 = names.index("slider_to_peg_1"), names.index("ground_to_slider_1")
    jx2, jy2 = names.index("slider_to_peg_2"), names.index("ground_to_slider_2")
    jp = klask.data.joint_pos.clone()
    jp[:, jx1], jp[:, jy1], jp[:, jx2], jp[:, jy2] = 0.0, -0.20, 0.15, 0.20
    klask.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    st = ball.data.default_root_state.clone()
    st[:, 0] = 0.0 + origins[:, 0]
    st[:, 1] = -0.085 + origins[:, 1]
    st[:, 2] = sf.BALL_Z + origins[:, 2]
    st[:, 7:13] = 0.0
    ball.write_root_state_to_sim(st)
    vt = torch.tensor([float(r[1]) for r in runs])
    dt = env.physics_dt
    steps = int(1.2 / dt)
    t_all, P_all, pegv = [], [], []
    v_cmd = torch.zeros(N)
    jids = [jx1, jy1, jx2, jy2]
    settle = int(0.2 / dt)  # the ball settles at rest first
    for k in range(steps + settle):
        y = klask.data.joint_pos[:, jy1]
        if k >= settle:
            v_cmd = torch.where(y < -0.05, torch.minimum(v_cmd + 10.0 * dt, vt), torch.clamp(v_cmd - 10.0 * dt, min=0.0))
        tgt = torch.zeros(N, 4)
        tgt[:, 1] = v_cmd
        klask.set_joint_velocity_target(tgt, joint_ids=jids)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt)
        if k >= settle:
            t_all.append((k - settle) * dt)
            P_all.append((ball.data.root_pos_w[:, 0:2] - origins[:, 0:2]).clone().numpy())
            pegv.append(klask.data.joint_vel[:, jy1].clone().numpy())
    env.close()
    t_all, P_all, pegv = np.array(t_all), np.stack(P_all), np.stack(pegv)
    cam = np.arange(0, len(t_all), int(round(CAM_DT / dt)))
    faces = (-0.16, 0.16, -0.2089, 0.2151)
    rows = []
    for i, (e, v) in enumerate(runs):
        r = analyse(t_all[cam], P_all[cam, i], np.abs(pegv[cam, i]), faces)
        if r is None:
            print(f"peg e {e} cmd {v}: no contact", flush=True)
            continue
        r.update(peg_e=e, cmd=v)
        rows.append(r)
        f = r["fit"]
        print(f"peg e {e} cmd {v:.1f}: peg {r['v_peg']:.2f} -> ball {r['v0']:.2f} (x{r['ratio']:.2f})"
              + ("" if f is None else f" | over {r['flight_s'] * 1e3:.0f} ms: v0 {f['v0']:.2f}, slide {f['a']:.2f} m/s2 for "
                                      f"{f['tr'] * 1e3:.0f} ms -> roll {f['vr']:.2f} (x{f['vr'] / f['v0']:.2f}), then "
                                      f"{f['b']:+.2f} m/s2, rms {f['rms_mm']:.2f} mm"), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": args.config, "block": block, "rows": rows}, indent=1))
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
