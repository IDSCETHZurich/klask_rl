"""s2r12n (2026-10-31): smoke_train_env.py plus the learned ball model checks: LearnedBallDrag counters (bounces,
peg-contact steps), its time per physics step, ball speeds / positions, bounce in/out speeds, and the ball tracks of
all envs saved to --out (npz) for a plot.

CPU smoke of the TRAINING env of a config (train_dreamer._make_env, exactly what the trainer builds; 2026-10-30).

Imports train_dreamer with a CPU AppLauncher (its module-level launcher reads sys.argv), composes the config with Hydra
as the trainer does, builds the env with the random-opponent wrapper instead of self-play (no model needed) and steps it
with smooth random learner actions. Prints the start-up lines of the env options and, at the end: how games ended
(termination terms), the serve bookkeeping, the blur sigmas, the per-game ball-physics draws, the magnet-peg gap and how
often a peg is within contact distance of a wall.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 112-127 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/smoke_train_env.py \
      --config config-sprite-r2-ft-s2r12b-dynbp --steps 400
"""

import argparse
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config-sprite-r2-ft-s2r12b-dynbp")
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--num-envs", type=int, default=8)
ap.add_argument("--overrides", nargs="*", default=[])
ap.add_argument("--out", default="/tmp/s2r12n/smoke_tracks.npz")
args, _ = ap.parse_known_args()

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402  (starts the simulator on the CPU)


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    """train_dreamer builds the actuator network on its default device (a GPU); this smoke runs on the CPU."""

    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    torch.set_num_threads(12)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=["device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}",
                                                          "logdir=/tmp/s2r12n/smoke_logdir"] + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    env = vec._env
    u = env.unwrapped
    chain = []
    e = env
    while hasattr(e, "env"):
        chain.append(type(e).__name__)
        e = e.env
    print("wrapper chain (outer -> inner):", " > ".join(chain), flush=True)
    print("events (reset):", [n for n, t in vars(u.cfg.events).items() if t is not None and getattr(t, "mode", "") == "reset"])
    print("terminations:", u.termination_manager.active_terms, flush=True)
    backlash = next((w for w in _iter(env) if type(w).__name__ == "MagnetBacklashWrapper"), None)
    n = u.num_envs
    vec.reset()
    klask, ball = u.scene["klask"], u.scene["ball"]
    drag = getattr(u, "ball_drag", None)
    learned = type(drag).__name__ == "LearnedBallDrag"
    print("ball drag:", type(drag).__name__, flush=True)
    if learned:
        drag.timing = True
        drag.log_bounces = []
    tr_p, tr_v, tr_d = [], [], []
    b1, b2 = klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]
    names = u.termination_manager.active_terms
    ends = {k: 0 for k in names}
    gaps, near_wall, blur, big = [], [], set(), []
    g = torch.Generator().manual_seed(0)
    act = torch.zeros(n, 2)
    done = torch.zeros(n, dtype=torch.bool)
    t0 = time.monotonic()
    for t in range(args.steps):
        if t % 10 == 0:
            act = (torch.rand(n, 2, generator=g) * 2 - 1)
        out, done = vec.step(act, done)
        tr_p.append((ball.data.root_pos_w - u.scene.env_origins).numpy().copy())
        tr_v.append(ball.data.root_lin_vel_w.numpy().copy())
        tr_d.append(done.numpy().copy() if hasattr(done, "numpy") else np.asarray(done))
        for k in names:
            ends[k] += int(u.termination_manager.get_term(k).sum())
        if backlash is not None:
            peg = backlash.peg_positions()
            gap = torch.stack([(backlash.magnet[:, 0:2] - peg[:, 0:2]).norm(dim=-1),
                               (backlash.magnet[:, 2:4] - peg[:, 2:4]).norm(dim=-1)], 1)
            gaps.append(gap.numpy())
            if gap.max() > 0.008:  # where does the peg fall far behind the magnet?
                e_, k_ = divmod(int(gap.argmax()), 2)
                bxy = (ball.data.root_pos_w[e_, 0:2] - u.scene.env_origins[e_, 0:2]).numpy()
                big.append((t, e_, k_, float(gap.max()) * 1000, backlash.magnet[e_, 2 * k_:2 * k_ + 2].numpy().round(4).tolist(),
                            peg[e_, 2 * k_:2 * k_ + 2].numpy().round(4).tolist(), bxy.round(4).tolist(), bool(done[e_])))
        for b in (b1, b2):
            p = klask.data.body_pos_w[:, b, 0:2] - u.scene.env_origins[:, 0:2]
            dw = torch.minimum(torch.minimum(0.16 - p[:, 0], p[:, 0] + 0.16), torch.minimum(0.2151 - p[:, 1], p[:, 1] + 0.2089))
            near_wall.append((dw < 0.008).numpy())
        if hasattr(u, "sprite_blur_sigma"):
            blur.update(round(float(v), 3) for v in u.sprite_blur_sigma.tolist())
        if (t + 1) % 100 == 0:
            print(f"step {t + 1}/{args.steps}: {(time.monotonic() - t0) / (t + 1):.2f} s/step; game ends so far {ends}", flush=True)
    print("\n=== smoke summary ===")
    print("game ends by termination term:", ends)
    si = getattr(u, "serve_info", None)
    if si is not None:
        print(f"serves {si['count_serves']}, kick-offs {si['count_kickoffs']}, fallbacks {si['count_fallbacks']}")
    bi = getattr(u, "ball_physics_info", None)
    if bi is not None:
        print(f"ball physics per game: wall restitution {bi['wall_restitution'].min():.3f}-{bi['wall_restitution'].max():.3f}, "
              f"decel scale {bi['decel_scale'].min():.3f}-{bi['decel_scale'].max():.3f}; drag installed "
              f"{getattr(u, 'ball_drag', None) is not None}")
        if "sliding_friction" in bi:  # sys-ID Level 1 options (2026-10-30)
            import omni.usd
            from klask_rl.tasks.manager_based.klask_rl import sim_fidelity as sf

            cap = omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Ball").GetAttribute(
                "physxRigidBody:maxAngularVelocity").Get()
            pe = bi["peg_restitution"]
            print(f"  wall bounce restitution (combined) {bi['wall_bounce_restitution'].min():.3f}-"
                  f"{bi['wall_bounce_restitution'].max():.3f}; sliding friction {bi['sliding_friction'].min():.3f}-"
                  f"{bi['sliding_friction'].max():.3f}; rolling decel {bi['rolling_decel'].min():.3f}-"
                  f"{bi['rolling_decel'].max():.3f} m/s^2; peg restitution {pe.min():.3f}-{pe.max():.3f} (mean {pe.mean():.3f})")
            mats = klask.root_physx_view.get_material_properties()
            print(f"  ball material env0 {sf.ball_material(u, [0])[0].tolist()}; ball spin cap {cap:.0f} deg/s; "
                  f"Ground env0 {mats[0, sf._shape_ids(klask, 'Ground')[0]].tolist()}, Wall env0 "
                  f"{mats[0, sf._shape_ids(klask, 'Wall_.*')[0]].tolist()}, Peg_1 env0 {mats[0, sf._shape_ids(klask, 'Peg_1')[0]].tolist()}")
            w = ball.data.root_ang_vel_w.norm(dim=-1)
            print(f"  ball |omega| now: max {w.max():.1f} rad/s (cap 100 rad/s before)")
    print("blur sigmas seen:", sorted(blur))
    elapsed = time.monotonic() - t0
    P, V = np.stack(tr_p), np.stack(tr_v)
    sp = np.linalg.norm(V[..., 0:2], axis=-1)
    print(f"ball speed per env step: median {np.median(sp):.3f}, p95 {np.percentile(sp, 95):.3f}, p99 {np.percentile(sp, 99):.3f}, max {sp.max():.3f} m/s; "
          f"finite {bool(np.isfinite(P).all() and np.isfinite(V).all())}; x range {P[..., 0].min():.4f}..{P[..., 0].max():.4f}, "
          f"y range {P[..., 1].min():.4f}..{P[..., 1].max():.4f}, z range {P[..., 2].min():.4f}..{P[..., 2].max():.4f}; |vz| max {np.abs(V[..., 2]).max():.3f}")
    if learned:
        st = drag.stats
        print(f"learned ball model: {st}; per physics step {st['learned_s'] / max(st['steps'], 1) * 1e3:.3f} ms of {elapsed / args.steps / 20 * 1e3:.3f} ms "
              f"({st['learned_s'] / elapsed:.1%} of the wall time, {n} envs); e_offset per env {drag.e_offset.numpy().round(3).tolist()}")
        lb = drag.log_bounces
        if lb:
            vin = np.array([np.hypot(*r[2]) for r in lb]); vout = np.array([np.hypot(*r[3]) for r in lb]); vpx = np.array([np.hypot(*r[4]) for r in lb])
            vn_in = np.array([abs(r[2][r[1]]) for r in lb]); vn_out = np.array([abs(r[3][r[1]]) for r in lb])
            k = vin > 0.1
            print(f"bounces logged {len(lb)} ({int(k.sum())} with incoming > 0.1 m/s): speed kept median {np.median(vout[k] / vin[k]):.2f} "
                  f"(PhysX alone would have given {np.median(vpx[k] / vin[k]):.2f}), normal kept median {np.median(vn_out[k] / np.maximum(vn_in[k], 1e-6)):.2f}, "
                  f"max outgoing {vout.max():.2f} m/s, any out > in: {int((vout > vin + 1e-6).sum())}")
    import os as _os
    _os.makedirs(_os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, pos=P, vel=V, done=np.stack(tr_d), dt=u.step_dt,
                        bounces=np.array([[r[0], r[1], *r[2], *r[3], *r[4]] for r in (drag.log_bounces or [])]) if learned else np.zeros((0, 8)))
    print("saved", args.out)
    if gaps:
        gp = np.concatenate(gaps).ravel() * 1000
        print(f"magnet-peg gap: median {np.median(gp):.2f} mm, p95 {np.percentile(gp, 95):.2f}, max {gp.max():.2f}; d per peg "
              f"{(backlash.d * 1000).numpy().round(2).tolist()}")
    print(f"steps with a magnet-peg gap > 8 mm: {len(big)}; first ones (t, env, peg, gap mm, magnet, peg, ball, done):")
    for row in big[:12]:
        print("  ", row)
    print(f"peg within 8 mm of a wall face (contact distance): {np.mean(np.concatenate(near_wall)):.2%} of peg-steps")
    print(f"obs keys: {list(out.keys())}; image {tuple(out['image'].shape)}")
    vec._env.close()


def _iter(env):
    e = env
    while e is not None:
        yield e
        e = getattr(e, "env", None)


if __name__ == "__main__":
    import os
    import traceback

    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # closing the app can hang on the CPU after a failure
    sys.stdout.flush()
    os._exit(0)
