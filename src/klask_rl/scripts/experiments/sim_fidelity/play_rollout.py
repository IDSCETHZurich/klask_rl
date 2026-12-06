"""Ball physics IN PLAY: self-play of a Dreamer checkpoint in the evaluation env of a config, measured like the rig
(CPU only, 2026-10-30). Same protocol as the rig session's sim rollouts (7.375M in both seats, opponent command zeroed)
and as scripts/fwd_share: tournament evaluation env (_make_eval_env(..., tournament=True)), 30 s games, all scoring
terminations, no domain randomisation. Records the ball (position, PhysX velocity, spin) and both pegs at 50 Hz, then
measures wall bounces (60 ms line fits) and the rolling deceleration by speed bin on frames > 3 cm from the walls and
> 6 cm from both pegs, as ball_physics_test.py does.

    cd <code copy> && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl nice -n 10 taskset -c 37-52 \
      /workspace/isaaclab/_isaac_sim/python.sh scripts/experiments/sim_fidelity/play_rollout.py \
      --env-config scripts/dreamer/config-sprite-r2-ft-s2r12b-dynbp.yaml --out logs/experiments/s2r12b_sim_fidelity/play_after.npz
"""

import argparse
import json
import pathlib
import sys
import time
import traceback

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
POLICY = "logs/dreamer/training/r2_pfsp_v2/ft_s2r12_lowlat_dynbp/checkpoint_7375008.pt"
POLICY_CONFIG = "logs/dreamer/training/r2_pfsp_v2/ft_s2r12_lowlat_dynbp/.hydra/config.yaml"
ACTUATOR = ("/workspace/klask_rl/logs/actuator_model/data/5bar_lowlatF2_20261028_encoder/checkpoints/"
            "model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon10_with_states_encoder_train_seed0.pt")
BINS = [(0.2, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 1.5)]
DT = 0.02
FACES = (0.16, 0.16, 0.2151, 0.2089)  # +x, -x (abs), +y, -y (abs): measured wall faces


def main():
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser()
    ap.add_argument("--env-config", required=True)
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--policy-config", default=POLICY_CONFIG)
    ap.add_argument("--actuator", default=ACTUATOR, help="env.actuator_model.checkpoint (lowlatF2 seed 0, as s2r12/s2r12b)")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    args.headless = True
    args.enable_cameras = True
    args.device = "cpu"
    launcher = AppLauncher(args)
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


def resolve(p):
    p = pathlib.Path(p)
    return p if p.is_absolute() else ROOT / p


def env_block(args):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(resolve(args.env_config))
    cfg.seed = args.seed
    cfg.device = "cpu"
    env = OmegaConf.to_container(cfg.env, resolve=True)
    env["device"] = "cpu"
    env["seed"] = args.seed
    env["episode_length_s"] = 30.0
    env["actuator_model"]["checkpoint"] = args.actuator
    env["terminations"] = {k: True for k in ("time_out", "goal_scored", "goal_conceded", "player_in_goal", "opponent_in_goal")}
    env["domain_randomization"] = {k: {"enable": False} for k in ("ball_mass", "material_ball", "material_board",
                                                                     "material_peg", "actuator")}
    return OmegaConf.create(env)


def run(args):
    import random

    import gymnasium as gym
    import torch
    from omegaconf import OmegaConf

    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(ROOT / "scripts/dreamer"))
    sys.path.insert(0, str(ROOT / "scripts/tournament"))
    from evaluation import _load_dreamer_agent, _make_eval_env
    from policies import DreamerPolicy

    env_cfg = env_block(args)
    n = args.num_envs
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env, _ = _make_eval_env(env_cfg, n, tournament=True)
    u = env.unwrapped
    klask, ball = u.scene["klask"], u.scene["ball"]
    b1, b2 = klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]
    org = u.scene.env_origins
    rec = {k: [] for k in ("ball", "vel", "spin", "peg1", "peg2", "done")}
    with torch.inference_mode():
        obs, _ = env.reset(seed=args.seed)
        model_cfg = OmegaConf.load(resolve(args.policy_config))
        model_cfg.device = "cpu"
        model_cfg.model.compile = False
        spaces = dict(env.unwrapped.single_observation_space.spaces)
        for flag in ("is_first", "is_terminal", "is_last"):
            spaces[flag] = gym.spaces.Box(0, 1, (1,), dtype=bool)
        agents = []
        for seat in (0, 1):
            model = _load_dreamer_agent(model_cfg, gym.spaces.Dict(spaces), gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
                                        str(resolve(args.policy)), "cpu")
            agents.append(DreamerPolicy(model, n, seat, "zero", args.seed + 10000 + seat, "aligned"))
        obs, _ = env.reset(seed=args.seed)
        previous = torch.zeros(n, 4)
        is_first = torch.ones(n, dtype=torch.bool)
        t0 = time.monotonic()
        for step in range(args.steps):
            actions = torch.cat([a.action(obs, is_first, previous) for a in agents], dim=-1)
            previous = actions.clone()
            obs, _, term, trunc, _ = env.step(actions)
            is_first = (term | trunc).bool()
            rec["ball"].append((ball.data.root_pos_w[:, 0:2] - org[:, 0:2]).clone())
            rec["vel"].append(ball.data.root_lin_vel_w[:, 0:2].clone())
            rec["spin"].append(ball.data.root_ang_vel_w.clone())
            rec["peg1"].append((klask.data.body_pos_w[:, b1, 0:2] - org[:, 0:2]).clone())
            rec["peg2"].append((klask.data.body_pos_w[:, b2, 0:2] - org[:, 0:2]).clone())
            rec["done"].append(is_first.clone())
            if (step + 1) % 100 == 0:
                print(f"step {step + 1}/{args.steps}: {(time.monotonic() - t0) / (step + 1):.2f} s/step, "
                      f"{int(torch.stack(rec['done']).sum())} games ended", flush=True)
    arr = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arr, env_config=str(args.env_config), policy=str(args.policy))
    res = analyse(arr)
    res["env_config"] = str(args.env_config)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    env.close()


def _slope(t, x):
    t = t - t.mean()
    return float((t * (x - x.mean())).sum() / (t * t).sum())


def analyse(a):
    P, V, W, P1, P2, D = a["ball"], a["vel"], a["spin"], a["peg1"], a["peg2"], a["done"]
    T, N, _ = P.shape
    hxp, hxn, hyp, hyn = FACES
    bounces = {"side": [], "end": []}
    decel = {b: [] for b in BINS}
    dec_roll = {b: [] for b in BINS}
    moving = 0
    for n in range(N):
        p, v, w = P[:, n], V[:, n], W[:, n]
        dpeg = np.minimum(np.linalg.norm(p - P1[:, n], axis=-1), np.linalg.norm(p - P2[:, n], axis=-1))
        dwall = np.minimum.reduce([hxp - p[:, 0], p[:, 0] + hxn, hyp - p[:, 1], p[:, 1] + hyn])
        bad = np.zeros(T, bool)
        for k in np.nonzero(D[:, n])[0]:
            bad[max(0, k - 3):k + 4] = True
        events = np.zeros(T, bool)
        for kind, ax in (("side", 0), ("end", 1)):
            faces = (hxp, hxn) if ax == 0 else (hyp, hyn)
            oth = (hyp, hyn) if ax == 0 else (hxp, hxn)
            for k in range(1, T):
                a_, b_ = v[k - 1, ax], v[k, ax]
                if a_ * b_ >= 0 or abs(a_) < 0.05:
                    continue
                near = (faces[0] - max(p[k - 1, ax], p[k, ax]) < 0.02) if a_ > 0 else (min(p[k - 1, ax], p[k, ax]) + faces[1] < 0.02)
                if not near:
                    continue
                events[max(0, k - 4):k + 4] = True
                lo, hi = k - 4, k + 4
                if lo < 0 or hi > T or bad[lo:hi].any() or dpeg[lo:hi].min() < 0.06:
                    continue
                o = 1 - ax
                if np.min(np.minimum(oth[0] - p[lo:hi, o], p[lo:hi, o] + oth[1])) < 0.02:
                    continue
                if np.ptp(np.sign(v[k:hi, ax])) > 0 or np.ptp(np.sign(v[lo:k, ax])) > 0:
                    continue
                tb, ta = np.arange(lo, k) * DT, np.arange(k, hi) * DT
                vn_b, vn_a = abs(_slope(tb, p[lo:k, ax])), abs(_slope(ta, p[k:hi, ax]))
                vt_b, vt_a = _slope(tb, p[lo:k, o]), _slope(ta, p[k:hi, o])
                if vn_b > 0.1:
                    bounces[kind].append([vn_b, vn_a, vt_b, vt_a])
        s = np.linalg.norm(v, axis=-1)
        slip = np.hypot(v[:, 0] - 0.007 * w[:, 1], v[:, 1] + 0.007 * w[:, 0])
        free = (dwall > 0.03) & (dpeg > 0.06) & ~events & ~bad
        moving += int((s > 0.05).sum())
        for k in range(1, T - 1):
            if free[k - 1] and free[k] and free[k + 1]:
                dec = -(s[k + 1] - s[k - 1]) / (2 * DT)
                for b in BINS:
                    if b[0] <= s[k] < b[1]:
                        decel[b].append(dec)
                        if slip[k] < 0.02:
                            dec_roll[b].append(dec)
    out = {}
    for kind, rows in bounces.items():
        r = np.array(rows).reshape(-1, 4)
        tan = np.abs(r[:, 2]) > 0.1
        out[f"{kind}_bounces"] = int(len(r))
        out[f"{kind}_normal"] = float(np.median(r[:, 1] / r[:, 0])) if len(r) else None
        out[f"{kind}_tangential"] = float(np.median(r[tan, 3] / r[tan, 2])) if tan.any() else None
    out["decel"] = {f"{b[0]}-{b[1]}": [float(np.mean(x)) if x else None, len(x)] for b, x in decel.items()}
    out["decel_rolling_frames"] = {f"{b[0]}-{b[1]}": [float(np.mean(x)) if x else None, len(x)] for b, x in dec_roll.items()}
    out["games_ended"] = int(D.sum())
    out["ball_moving_share"] = moving / (T * N)
    return out


if __name__ == "__main__":
    main()
