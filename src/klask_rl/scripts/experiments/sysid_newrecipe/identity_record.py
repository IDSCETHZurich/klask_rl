"""Flag-off identity check of the sys-ID new recipe copy (2026-11-18, CPU only).

Builds the TRAINING env (train_dreamer._make_env of --code-root, random-opponent wrapper, trajectory mirroring on) and
steps it with the scripted learner of scripts/experiments/aim_reward/smoke_aim_env.py (even envs shoot at the hole,
odd envs random). Records per step: every observation key the trainer sees (float arrays in full; uint8 images as one
SHA-256 per env and step plus their pixel sums), rewards, opponent rewards, flags, ball and peg positions and the
wrapper chain. Run once per code copy with the same seed, then compare with --compare A.npz B.npz.

    cd /opt/klask_sysid_newrecipe_20261118 && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH=<code-root>/source/klask_rl nice -n 19 taskset -c 100-105 /workspace/isaaclab/_isaac_sim/python.sh \
      scripts/experiments/sysid_newrecipe/identity_record.py --code-root <code-root> --out OUT [--overrides ...]
"""

import argparse
import hashlib
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-final")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--num-envs", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default="")
ap.add_argument("--overrides", nargs="*", default=[])
ap.add_argument("--compare", nargs="*", default=None)
args, _ = ap.parse_known_args()


def compare(paths):
    import numpy as np

    ref = np.load(paths[0], allow_pickle=False)
    ok = True
    keys = sorted(k for k in ref.files)
    print(f"reference {paths[0]}: keys {len(keys)}; reward sum {ref['reward'].sum():.6f}, terminal steps "
          f"{int(ref['is_terminal'].sum())}, steps x envs {ref['reward'].shape}")
    for p in paths[1:]:
        other = np.load(p, allow_pickle=False)
        if sorted(other.files) != keys:
            print(f"{p}: KEY SETS DIFFER: only ref {set(keys) - set(other.files)}, only other {set(other.files) - set(keys)}")
            ok = False
        for k in keys:
            if k not in other.files:
                continue
            a, b = ref[k], other[k]
            eq = a.shape == b.shape and np.array_equal(a, b)
            if not eq:
                if a.shape == b.shape and a.dtype.kind in "fiub":
                    print(f"  {k:28s} DIFFERS (max |diff| {np.abs(a.astype(float) - b.astype(float)).max():.3e})")
                else:
                    print(f"  {k:28s} DIFFERS (shapes {a.shape} vs {b.shape})")
            ok &= eq
        print(f"{p}: {'identical in all ' + str(len(keys)) + ' arrays' if ok else 'DIFFERENCES FOUND'}")
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
    return 0 if ok else 1


if args.compare:
    sys.exit(compare(args.compare))

ROOT = pathlib.Path(args.code_root).resolve()
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402  (starts the simulator on the CPU)

assert pathlib.Path(td.__file__).resolve().is_relative_to(ROOT), (td.__file__, ROOT)


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper


def _iter(env):
    e = env
    while e is not None:
        yield e
        e = getattr(e, "env", None)


def scripted_actions(t, ball, peg, goal, gen, state):
    """As smoke_aim_env.py: even envs chase the ball and shoot at the hole, odd envs move smoothly at random."""
    import torch

    n = ball.shape[0]
    if t % 10 == 0:
        state["rand"] = torch.rand(n, 2, generator=gen) * 2 - 1
        state["aim"] = (torch.rand(n, generator=gen) - 0.5) * 0.12
    tgt_goal = torch.stack((goal[0] + state["aim"], torch.full((n,), goal[1])), -1)
    to_goal = tgt_goal - ball
    to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    behind = ball - 0.03 * to_goal
    rel = behind - peg
    near = rel.norm(dim=-1) < 0.012
    cmd = torch.where(near[:, None], to_goal * 1.0, (rel * 12.0).clamp(-1, 1))
    cmd = cmd + 0.15 * (torch.rand(n, 2, generator=gen) * 2 - 1)
    even = (torch.arange(n) % 2 == 0)[:, None]
    return torch.where(even, cmd, state["rand"]).clamp(-1, 1)


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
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
    chain = [type(e).__name__ for e in _iter(env)]
    print("wrapper chain (outer -> inner):", " > ".join(chain), flush=True)
    n = u.num_envs
    klask, ball = u.scene["klask"], u.scene["ball"]
    b1, b2 = klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]
    org = u.scene.env_origins[:, 0:2]
    goal = u.termination_manager.get_term_cfg("goal_scored").params["goal"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    vec.reset()
    state = {}
    done = torch.zeros(n, dtype=torch.bool)
    rec = {}

    def put(k, v):
        rec.setdefault(k, []).append(v)

    t0 = time.monotonic()
    for t in range(args.steps):
        bp = ball.data.root_pos_w[:, 0:2] - org
        p1 = klask.data.body_pos_w[:, b1, 0:2] - org
        act = scripted_actions(t, bp, p1, goal, gen, state)
        trans, done = vec.step(act, done)
        for k in sorted(trans.keys()):
            v = trans[k]
            if not torch.is_tensor(v):
                continue
            v = v.detach().cpu()
            if v.dtype == torch.uint8 and v.dim() >= 3:
                flat = v.reshape(n, -1).numpy()
                put("obs_sha_" + k, np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in flat]))
                put("obs_sum_" + k, flat.astype(np.int64).sum(-1))
            else:
                put("obs_" + k, v.numpy().copy())
        put("rm_reward", u.reward_buf.clone().numpy())
        put("ball", bp.numpy().copy())
        put("ball_vel", ball.data.root_lin_vel_w[:, 0:2].clone().numpy())
        put("peg1", p1.numpy().copy())
        put("peg2", (klask.data.body_pos_w[:, b2, 0:2] - org).clone().numpy())
        put("action", act.numpy().copy())
        put("reset_buf", torch.as_tensor(u.reset_buf).clone().numpy())
        if (t + 1) % 100 == 0:
            print(f"step {t + 1}/{args.steps}: {(time.monotonic() - t0) / (t + 1):.3f} s/step", flush=True)
    arrays = {k: np.stack(v) for k, v in rec.items()}
    arrays["reward"] = arrays["obs_reward"][..., 0] if "obs_reward" in arrays else arrays["rm_reward"]
    arrays["is_terminal"] = arrays["obs_is_terminal"] if "obs_is_terminal" in arrays else arrays["reset_buf"]
    arrays["chain"] = np.array(chain)
    np.savez_compressed(str(out) + ".npz", **arrays)
    print(f"saved {out}.npz: {len(arrays)} arrays ({', '.join(sorted(arrays))}); reward sum {arrays['reward'].sum():.4f}, "
          f"terminal steps {int(arrays['is_terminal'].sum())}", flush=True)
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
