"""Image-shift augmentation check in the TRAINING env (2026-11-18, CPU): env.image_shift on, 120 steps x 8 envs.
The wrapper's input and output images are recorded each step: the output must equal the input shifted by the env's
(dy, dx) with repeated edges, the shifts must lie in [-max_px, max_px], stay fixed within an episode and change only at
episode starts; the state observations must be untouched. Writes <out>.json."""

import argparse
import json
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-final")
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--threads", type=int, default=3)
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


def _iter(env):
    e = env
    while e is not None:
        yield e
        e = getattr(e, "env", None)


def main():
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=["device=cpu", "sim_device=cpu", "env.env_num=8", "seed=0",
                                                          f"logdir={out.parent}/logdir_{out.name}"] + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    env = vec._env
    w = next(e for e in _iter(env) if type(e).__name__ == "ImageShiftWrapper")
    rec = []
    orig = w._apply

    def apply(obs):
        o = orig(obs)
        rec.append({k: (obs[k].clone(), o[k].clone()) for k in w.keys if k in obs} | {"shift": w.shift.clone(),
                    "policy_same": bool(torch.equal(obs["policy"], o["policy"]))})
        return o

    w._apply = apply
    vec.reset()
    done = torch.zeros(8, dtype=torch.bool)
    starts = []
    gen = torch.Generator().manual_seed(0)
    for t in range(args.steps):
        act = torch.rand(8, 2, generator=gen) * 2 - 1
        _, done = vec.step(act, done)
        starts.append(done.clone())
    bad, maxs, changes_mid, changes_start, n_ep_starts = 0, 0, 0, 0, 0
    for i, r in enumerate(rec):
        sh = r["shift"]
        maxs = max(maxs, int(sh.abs().max()))
        for k_i, k in enumerate(w.keys):
            if k not in r:
                continue
            x, y = r[k]
            n, h, wd = x.shape[0], x.shape[1], x.shape[2]
            for e in range(n):
                dy, dx = int(sh[e, k_i, 0]), int(sh[e, k_i, 1])
                ys = (torch.arange(h) - dy).clamp(0, h - 1)
                xs = (torch.arange(wd) - dx).clamp(0, wd - 1)
                bad += int(not torch.equal(y[e], x[e][ys][:, xs]))
        if i > 0:
            diff = (sh != rec[i - 1]["shift"]).any(-1).any(-1)
            st = starts[i - 1] if i - 1 < len(starts) else torch.zeros(8, dtype=torch.bool)
            changes_mid += int((diff & ~st).sum())
            changes_start += int((diff & st).sum())
            n_ep_starts += int(st.sum())
    res = {"steps": len(rec), "image_mismatches": bad, "max_abs_shift": maxs, "shift_changes_mid_episode": changes_mid,
           "shift_changes_at_episode_start": changes_start, "episode_starts": n_ep_starts,
           "state_obs_untouched": all(r["policy_same"] for r in rec),
           "nonzero_shift_share": float(sum(int((r["shift"] != 0).any(-1).sum()) for r in rec) / (len(rec) * 8 * len(w.keys)))}
    print("SHIFT:", json.dumps(res), flush=True)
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
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
