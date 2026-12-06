"""Self-play rollout on the CPU with a Dreamer checkpoint on both seats, in the TRAINING env (train_dreamer._make_env
with the DreamerSelfPlayWrapper), to count goals with the stock rule vs env.goal_model (2026-11-16).

Both seats sample from their policies as in training (learner agent.act(eval=False), opponent wrapper sampling).
At every env step, before resets, the stock rule's condition (ball centre within 19.05 mm of a hole centre and
slower than 5 m/s) is recorded per hole, next to the termination terms and the goal model's counters.

    cd /opt/klask_goal_model && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 19 taskset -c 48-63 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/goal_model/selfplay_rollout.py \
      --checkpoint CKPT --run-config RUN/.hydra/config.yaml --steps 3000 --out OUT [--set env.goal_model.enable=true ...]
"""

import argparse
import pathlib
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--run-config", required=True)
ap.add_argument("--num-envs", type=int, default=16)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--out", required=True)
ap.add_argument("--goal-model-yaml", default="", help="yaml file with an env.goal_model block to merge")
ap.add_argument("--set", nargs="*", default=[], help="OmegaConf dotlist overrides, e.g. env.goal_model.mode=shadow")
args, _ = ap.parse_known_args()

ROOT = pathlib.Path(args.code_root).resolve()
sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402

assert pathlib.Path(td.__file__).resolve().is_relative_to(ROOT), (td.__file__, ROOT)


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper


def main():
    import numpy as np
    import torch
    from omegaconf import OmegaConf, open_dict

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(args.run_config)
    with open_dict(cfg):
        cfg.device = "cpu"
        cfg.sim_device = "cpu"
        cfg.train_devices = ["cpu"]
        cfg.model.compile = False
        cfg.env.device = "cpu"
        cfg.env.env_num = int(args.num_envs)
        cfg.env.seed = int(args.seed)
        cfg.seed = int(args.seed)
        cfg.logdir = str(out.parent / f"logdir_{out.name}")
        if args.goal_model_yaml:
            cfg.env.goal_model = OmegaConf.load(args.goal_model_yaml).env.goal_model
        if args.set:
            cfg.merge_with(OmegaConf.from_dotlist(list(args.set)))
    _, task = cfg.env.task.split("_", 1)
    sp_raw = cfg.get("self_play", None)
    sp_cfg = dict(OmegaConf.to_container(sp_raw, resolve=True)) if OmegaConf.is_config(sp_raw) else {}
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=True,
                       self_play_config=sp_cfg.get("config", sp_cfg), prioritized_cfg=cfg.buffer.prioritized,
                       trajectory_mirroring=False)
    u = vec._env.unwrapped
    spw = td._self_play_wrapper
    from checkpoint_loaders import _load_dreamer_agent

    agent = _load_dreamer_agent(cfg, vec.observation_space, vec.action_space, args.checkpoint, "cpu")
    spw.set_opponent(agent, device="cpu")
    n = u.num_envs
    ball = u.scene["ball"]
    org = u.scene.env_origins[:, 0:2]
    tm = u.termination_manager
    names = list(tm.active_terms)
    holes = {k: tm.get_term_cfg(k).params["goal"] for k in ("goal_conceded", "goal_scored")}
    hole_c = torch.tensor([[holes[k][0], holes[k][1]] for k in ("goal_conceded", "goal_scored")])
    gm = getattr(u, "goal_model", None)
    print("terms:", names, "holes:", holes, "goal model:", None if gm is None else gm.cfg["mode"], flush=True)
    rec = {"old": [], "terms": [], "ball": []}
    orig_compute = tm.compute

    def compute_and_record():
        r = orig_compute()
        bp = ball.data.root_pos_w[:, 0:2] - org
        sp = ball.data.root_lin_vel_w[:, 0:2].norm(dim=-1)
        d = (bp[:, None, :] - hole_c[None]).norm(dim=-1)
        rec["old"].append(((d <= 0.01905) & (sp[:, None] <= 5.0)).clone())
        rec["ball"].append(torch.cat([bp, ball.data.root_lin_vel_w[:, 0:2]], dim=-1).clone())
        rec["terms"].append(torch.stack([tm.get_term(k).clone() for k in names], dim=-1))
        return r

    tm.compute = compute_and_record
    counters0 = None if gm is None else {k: getattr(gm, k).clone() for k in ("n_pass", "n_rim", "n_drop", "n_hop")}
    t0 = time.monotonic()
    with torch.inference_mode():
        vec.reset()
        done = torch.ones(n, dtype=torch.bool)
        state = agent.get_initial_state(n)
        act = state["action"].clone()
        for t in range(args.steps):
            trans, done = vec.step(act.detach(), done.detach())
            act, state = agent.act(trans, state, eval=False)
            if (t + 1) % 250 == 0:
                T = torch.stack(rec["terms"]).numpy()
                g = T[:, :, names.index("goal_scored")].sum() + T[:, :, names.index("goal_conceded")].sum()
                print(f"step {t + 1}/{args.steps}: {(time.monotonic() - t0) / (t + 1):.3f} s/step; goals {g}", flush=True)
    old = torch.stack(rec["old"]).numpy()
    ballrec = torch.stack(rec["ball"]).numpy().astype(np.float32)
    terms = torch.stack(rec["terms"]).numpy()
    extra = {}
    if gm is not None:
        for k in ("n_pass", "n_rim", "n_drop", "n_hop"):
            extra["gm_" + k] = (getattr(gm, k) - counters0[k]).numpy()
    bs = getattr(u, "biscuit_sim", None)  # 2026-11-18 (merged new recipe): biscuit event totals since the first reset
    if bs is not None:
        extra["bis_ev_names"] = np.array(bs.core.ev_names)
        extra["bis_ev_total"] = bs.core.ev_total.sum(0).cpu().numpy()
        print("biscuit events:", dict(zip(bs.core.ev_names, extra["bis_ev_total"].tolist())), flush=True)
    np.savez_compressed(str(out) + ".npz", old=old, terms=terms, ball=ballrec, names=np.array(names), step_dt=u.step_dt,
                        num_envs=n, steps=args.steps, mode="off" if gm is None else gm.cfg["mode"], **extra)
    g = terms[:, :, names.index("goal_scored")].sum() + terms[:, :, names.index("goal_conceded")].sum()
    minutes = n * args.steps * u.step_dt / 60
    print(f"saved {out}.npz: {minutes:.1f} table-minutes, goals {g} ({g / minutes:.2f} per table-minute)", flush=True)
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
