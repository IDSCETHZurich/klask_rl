"""Own-goal keep-out in the TRAINING env: how close does a peg get when it dives straight at its own hole (2026-11-18).

Both pegs: up to y = -0.08 (own frame) at their corner's x (25 steps), to a staging point 100 mm from the own hole centre
at 16 directions (-75..75 degrees from the board axis; 35 steps), then a straight dive at the hole centre for 50 steps with
the policy command scaled to --speeds (fractions of the 1.2 m/s command limit; the env's 18.5 m/s^2 rate cap applies).
Per physics step: the peg body centre's distance to the keep-out centre (0, -0.1765) own frame; per env step: the
CommandWallBrakeWrapper's anchor (its position estimate) and applied command; endings player_in_goal / opponent_in_goal.
Writes <out>.json.
"""

import argparse
import json
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
ap.add_argument("--config", default="config-sprite-sysid-newrecipe")
ap.add_argument("--num-envs", type=int, default=16)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--speeds", default="0.25,0.5,0.75,1.0")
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
KO_C = (0.0, -0.1765)


def _iter(env):
    e = env
    while e is not None:
        yield e
        e = getattr(e, "env", None)


def main():
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name=args.config, overrides=["device=cpu", "sim_device=cpu", f"env.env_num={args.num_envs}",
                                                          "seed=0", f"logdir={out.parent}/logdir_{out.name}"] + list(args.overrides))
    _, task = cfg.env.task.split("_", 1)
    vec = td._make_env(cfg.env, task, None, trainer_steps=cfg.trainer.steps, self_play=False,
                       prioritized_cfg=cfg.buffer.prioritized, trajectory_mirroring=True)
    env = vec._env
    u = env.unwrapped
    n = u.num_envs
    klask = u.scene["klask"]
    pegs = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
    org = u.scene.env_origins[:, 0:2]
    tm = u.termination_manager
    hole_y = abs(float(tm.get_term_cfg("goal_scored").params["goal"][1]))
    brake = next(w for w in _iter(env) if type(w).__name__ == "CommandWallBrakeWrapper")
    rnd = next(w for w in _iter(env) if type(w).__name__ == "KlaskRlRandomOpponentWrapper")
    opp = {"act": torch.zeros(n, 2)}
    rnd.step = lambda actions, *a, **k: rnd.env.step(torch.cat([actions, opp["act"]], dim=1), *a, **k)
    sub, on = [], {"on": False}
    inner_update = u.scene.update

    def record_update(*a, **k):
        r = inner_update(*a, **k)
        if on["on"]:
            sub.append(torch.cat([klask.data.body_pos_w[:, pegs[0], 0:2] - org, -(klask.data.body_pos_w[:, pegs[1], 0:2] - org)], -1).clone())
        return r

    u.scene.update = record_update
    hole = torch.tensor([0.0, -hole_y])
    ko = np.array(KO_C)
    th = torch.deg2rad(torch.linspace(-75.0, 75.0, n))
    stage = hole[None] + 0.10 * torch.stack((torch.sin(th), torch.cos(th)), -1)
    result = {"config": args.config, "overrides": args.overrides, "keepout_radius": brake._ko_r,
              "keepout_centre": KO_C, "hole_y": hole_y, "speeds": {}}
    names = list(tm.active_terms)
    for frac in [float(s) for s in args.speeds.split(",")]:
        vec.reset()
        done = torch.zeros(n, dtype=torch.bool)
        ends = {"player_in_goal": 0, "opponent_in_goal": 0}
        sub.clear()
        steps = []
        corner_x = None
        for t in range(110):
            p1 = (klask.data.body_pos_w[:, pegs[0], 0:2] - org).cpu()
            p2 = -(klask.data.body_pos_w[:, pegs[1], 0:2] - org).cpu()
            if t == 0:
                corner_x = (p1[:, 0].clone(), p2[:, 0].clone())
            if t < 25:
                g1 = torch.stack((corner_x[0], torch.full((n,), -0.08)), -1)
                g2 = torch.stack((corner_x[1], torch.full((n,), -0.08)), -1)
                a1, a2 = ((g1 - p1) * 10).clamp(-0.6, 0.6), ((g2 - p2) * 10).clamp(-0.6, 0.6)
            elif t < 60:
                a1, a2 = ((stage - p1) * 10).clamp(-0.6, 0.6), ((stage.flip(0) - p2) * 10).clamp(-0.6, 0.6)
            else:
                on["on"] = True
                d1, d2 = hole[None] - p1, hole[None] - p2
                a1 = frac * d1 / d1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a2 = frac * d2 / d2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            opp["act"] = a2
            _, done = vec.step(a1, done)
            if t >= 60:
                for k in ends:
                    ends[k] += int(tm.get_term(k).sum())
                anc = brake._pred.reshape(n, 2, 2).cpu().numpy()
                cmd = brake._v_prev.reshape(n, 2, 2).cpu().numpy()
                steps.append({"anchor_d": np.hypot(*(anc - ko).transpose(2, 0, 1)).tolist(),
                              "cmd_speed": np.hypot(cmd[..., 0], cmd[..., 1]).tolist()})
        on["on"] = False
        S = torch.stack(sub).numpy()  # (T, n, 4)
        d1 = np.hypot(S[:, :, 0] - ko[0], S[:, :, 1] - ko[1])
        d2 = np.hypot(S[:, :, 2] - ko[0], S[:, :, 3] - ko[1])
        dmin = np.concatenate([d1.min(0), d2.min(0)])
        anc_min = np.array([s["anchor_d"] for s in steps]).min(0).reshape(-1)
        result["speeds"][str(frac)] = {
            "command_m_s": round(1.2 * frac, 3),
            "dives": int(len(dmin)),
            "peg_to_keepout_centre_mm_min": round(1000 * float(dmin.min()), 1),
            "peg_to_keepout_centre_mm_median": round(1000 * float(np.median(dmin)), 1),
            "peg_to_keepout_centre_mm_max": round(1000 * float(dmin.max()), 1),
            "dives_inside_radius": int((dmin < brake._ko_r).sum()),
            "dives_deeper_than_5mm": int((dmin < brake._ko_r - 0.005).sum()),
            "anchor_to_keepout_centre_mm_min": round(1000 * float(anc_min.min()), 1),
            "anchor_to_keepout_centre_mm_median": round(1000 * float(np.median(anc_min)), 1),
            "peg_in_own_goal_endings": ends,
        }
        print(f"speed {frac}: {json.dumps(result['speeds'][str(frac)])}", flush=True)
    with open(str(out) + ".json", "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"saved {out}.json", flush=True)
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
