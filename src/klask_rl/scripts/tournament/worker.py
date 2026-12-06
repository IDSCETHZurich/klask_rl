"""Execute one tournament leg. Launched by run_tournament.py inside Isaac Lab."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def configuration_for_job(plan, job):
    """Retarget every resolved model/environment device, not only env.device.

    Per-agent hardware plans (match_hardware.py): the job's seats get their agents' blocks (seat_environment).
    """
    from match_hardware import seat_environment
    from omegaconf import OmegaConf

    device = job.get("device", plan["device"])

    def remap(value):
        if isinstance(value, dict):
            return {
                key: (
                    device
                    if key in ("device", "sim_device", "train_device")
                    else [device]
                    if key == "train_devices"
                    else remap(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [remap(item) for item in value]
        return value

    evaluation = remap(plan["evaluation_config"])
    if "per_agent_hardware" in evaluation["env"]:
        seat_environment(evaluation["env"], (job["seat0"], job["seat1"]))
    # Goal rule of this job (run_tournament `goal_rules`, 2026-11-18): "model" = the fitted goal model decides
    # (env.goal_model on, mode rule), "stock" = the 19.05 mm circle (env.goal_model off). No goal_rule: the provider env.
    rule = job.get("goal_rule")
    if rule is not None:
        block = dict(plan["goal_rules"]["goal_model"])
        evaluation["env"]["goal_model"] = {**block, "mode": "rule", "enable": True} if rule == "model" else {**block, "enable": False}
    cfg = OmegaConf.create(evaluation)
    cfg.device = device
    cfg.env.device = device
    cfg.seed = job["seed"]
    cfg.env.seed = job["seed"]
    return cfg


def seat_hardware_record(plan, job):
    """Per-agent hardware plans: each seat's agent, setting and block for metadata.json (else None)."""
    if plan.get("hardware", {}).get("setting") != "per_agent":
        return None
    return [
        {"seat": seat, "agent": name, **plan["hardware"]["per_agent"][name]}
        for seat, name in enumerate((job["seat0"], job["seat1"]))
    ]


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--job", required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    # Same renderer limits as train_dreamer.py: each process must not enable
    # multi-GPU rendering while the other GPU is running a separate leg.
    sys.argv += [
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/maxGpuCount=1",
    ]
    launcher = AppLauncher(args)
    try:
        return run(args, launcher.app)
    finally:
        launcher.app.close()


def run(args, simulation_app):
    # All simulator-dependent imports must follow AppLauncher.
    import random
    import signal

    import gymnasium as gym
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from policies import DreamerPolicy, FeedForwardPolicy, episode_quotas
    from raw_data import TrajectoryRecorder, export_games, utc_now, write_json
    from run_tournament import sha256
    from tqdm import tqdm

    if args.device.startswith("cuda:"):
        torch.cuda.set_device(args.device)
    plan = json.loads(args.manifest.read_text())
    job = next(j for j in plan["jobs"] if j["id"] == args.job)
    root = Path(plan["project_root"])
    sys.path.insert(0, str(root / "scripts/dreamer"))
    from evaluation import (
        _load_dreamer_agent,
        _load_fast_sac_opponent,
        _load_ppo_opponent,
        _make_eval_env,
    )
    from klask_rl.tasks.manager_based.klask_rl.eval_metrics import EvalMetricsTracker

    if args.device != job.get("device", plan["device"]):
        raise ValueError("Worker device differs from manifest")
    for path, expected in plan["source_sha256"].items():
        if sha256(root / path) != expected:
            raise ValueError(f"Source changed after preflight: {path}")
    for path, expected in plan["asset_sha256"].items():
        if sha256(root / path) != expected:
            raise ValueError(f"Sprite asset changed after preflight: {path}")
    for path, expected in plan["dependency_source_sha256"].items():
        if sha256(path) != expected:
            raise ValueError(f"Dependency changed after preflight: {path}")
    # Check again immediately before loading: latest.pt may change during a run.
    for name in (job["seat0"], job["seat1"]):
        spec = plan["agents"][name]
        for key in ("checkpoint", "config"):
            if key in spec and sha256(spec[key]) != spec[key + "_sha256"]:
                raise ValueError(f"{name} {key} changed after preflight")
    cfg = configuration_for_job(plan, job)
    # The shared block's learned actuator model, or each seat's (per-agent hardware: env.seat_hardware).
    for actuator in [cfg.env.get("actuator_model", {})] + [
        seat.get("actuator_model") or {} for seat in cfg.env.get("seat_hardware", [])
    ]:
        if actuator.get("enable") and sha256(actuator.checkpoint) != actuator.sha256:
            raise ValueError("Actuator checkpoint changed after preflight")
    seat_hardware = seat_hardware_record(plan, job)
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    torch.set_float32_matmul_precision("high")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    num_envs = min(plan["num_envs"], job["games"])
    env, _ = _make_eval_env(cfg.env, num_envs, tournament=True)
    tracker = None
    env_ids, episode_ids = [], []
    job_dir = args.manifest.parent / job["id"]
    job_dir.mkdir(exist_ok=True)
    OmegaConf.save(cfg, job_dir / "evaluation_config.yaml")
    device = env.unwrapped.device
    quotas = episode_quotas(job["games"], num_envs, device)
    completed = torch.zeros(num_envs, dtype=torch.long, device=device)
    interrupted = False
    started_at, start_time = utc_now(), time.monotonic()
    vector_steps = 0
    end_steps = []
    recorder = None

    def save():
        if tracker is None:
            return
        complete = tracker.total_games == job["games"] and (
            recorder is None or recorder.completed_games == tracker.total_games
        )
        temp = job_dir / "games.tmp.npz"
        tracker.save_npz(
            str(temp),
            metadata={
                "run_id": plan["run_id"],
                "job_id": job["id"],
                "seat0": job["seat0"],
                "seat1": job["seat1"],
                "condition": job["condition"],
                "seed": job["seed"],
                "requested_games": job["games"],
                "complete": complete,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "cuda_version": torch.version.cuda,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "cpu",
            },
            extra_arrays={
                "env_id": env_ids,
                "episode_id": episode_ids,
                "end_environment_steps": end_steps,
            },
        )
        temp.replace(job_dir / "games.npz")
        export_games(job_dir / "games.npz", job, plan["run_id"])
        write_json(
            job_dir / "metadata.json",
            {
                "schema_version": 1,
                "run_id": plan["run_id"],
                "job": job,
                "agents": {
                    name: {key: value for key, value in plan["agents"][name].items() if key != "inspection"}
                    for name in (job["seat0"], job["seat1"])
                },
                "config": "evaluation_config.yaml",
                "manifest": "../manifest.json",
                "started_at": started_at,
                "updated_at": utc_now(),
                "elapsed_seconds": time.monotonic() - start_time,
                "seed": job["seed"],
                "argv": sys.argv,
                "vector_steps": vector_steps,
                "environment_steps": vector_steps * num_envs,
                "num_envs": num_envs,
                "games": tracker.total_games,
                "complete": complete,
                "recorded_trajectory_games": recorder.completed_games if recorder is not None else None,
                "step_unit": "one environment transition; includes steps in quota-finished environments",
                "random_input": "independent Uniform[-1,1] per component, dedicated seeded generator",
                "action_timing": job.get("action_timing", "aligned"),
                # Match hardware when the config sets one (the resolved block is in evaluation_config.yaml).
                **({"hardware": plan["hardware"]["setting"]} if "hardware" in plan else {}),
                **({"seat_hardware": seat_hardware} if seat_hardware is not None else {}),
                "device": str(device),
                "torch_version": torch.__version__,
            },
        )

    try:
        with torch.inference_mode():
            observations, _ = env.reset(seed=job["seed"])
            agents = []
            for seat, name in enumerate((job["seat0"], job["seat1"])):
                spec = plan["agents"][name]
                kind = spec["kind"]
                if kind == "dreamer":
                    model_cfg = cfg
                    if name != "D-RSSM":
                        model_cfg = OmegaConf.load(spec["config"])
                        model_cfg.device = str(device)
                        model_cfg.model.compile = False
                    spaces = dict(env.unwrapped.single_observation_space.spaces)
                    for flag in ("is_first", "is_terminal", "is_last"):
                        spaces[flag] = gym.spaces.Box(0, 1, (1,), dtype=bool)
                    # State-based agents were trained on the 12 raw state values per seat.
                    state_dim = 12 if OmegaConf.select(model_cfg, "env.state_only", default=False) else None
                    state_units = None
                    if state_dim is not None:
                        for key in ("policy", "opponent"):
                            spaces[key] = gym.spaces.Box(-np.inf, np.inf, (state_dim,), dtype=np.float32)
                        if OmegaConf.select(model_cfg, "env.state_units", default=False):
                            from klask_rl.tasks.manager_based.klask_rl.env_cfg.klask_rl_observations_cfg import (
                                state_unit_vector,
                            )

                            # The agent's TRAINING command limit (the peg-velocity unit), not the match env's:
                            # the D-RSSM entry's cfg.env carries the match hardware when the config sets one.
                            train_env = model_cfg.env if name != "D-RSSM" else OmegaConf.load(spec["config"]).env
                            state_units = state_unit_vector(train_env.max_velocity)
                    # 5-bar sim-to-real runs (2026-10-27): own-state input (encoder copies, with the run's errors)
                    # and position + velocity actions (4 columns, converted from the exact own-position copies).
                    # (The D-RSSM entry's cfg.env is the match env; these two keys come unchanged from its training.)
                    agent_env = model_cfg.get("env") or {}
                    copies = cfg.env.get("own_state_copies")
                    own_state_keys, position_velocity, action_dim = None, None, 2
                    if agent_env.get("own_state_only", False):
                        own_state_keys = list(copies.encoder["keys"] if copies.get("encoder") else copies.true_keys)
                        for key in ("policy", "opponent"):
                            spaces[key] = gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32)
                    if str(agent_env.get("action_mode", "velocity")) == "position_velocity":
                        pv = agent_env.get("position_velocity") or {}
                        position_velocity = {
                            "keys": list(copies.true_keys),
                            "max_velocity": float(agent_env.max_velocity),
                            "kp": float(pv.get("kp", 10.0)),
                            "box_x": [float(v) for v in pv.get("box_x", (-0.15, 0.15))],
                            "box_y": [float(v) for v in pv.get("box_y", (-0.20, -0.03))],
                        }
                        action_dim = 4
                    model = _load_dreamer_agent(
                        model_cfg,
                        gym.spaces.Dict(spaces),
                        gym.spaces.Box(-1, 1, (action_dim,), dtype=np.float32),
                        spec["checkpoint"],
                        device,
                    )
                    condition = job.get("agent_conditions", {}).get(name, job["condition"])
                    agents.append(
                        DreamerPolicy(
                            model,
                            num_envs,
                            seat,
                            condition,
                            job["seed"] + 10000 + seat,
                            job.get("action_timing", "aligned"),
                            state_dim=state_dim,
                            state_units=state_units,
                            own_state_keys=own_state_keys,
                            position_velocity=position_velocity,
                        )
                    )
                else:
                    if kind == "ppo":
                        obs_space = env.unwrapped.single_observation_space["policy" if seat == 0 else "opponent"]
                        model = _load_ppo_opponent(
                            spec["config"],
                            spec["checkpoint"],
                            num_envs,
                            device,
                            obs_space,
                        )
                    else:
                        model = _load_fast_sac_opponent(spec["checkpoint"], device)
                    agents.append(FeedForwardPolicy(model, kind, seat, observations))
            # rl_games Runner.load() applies the PPO training seed. Restore the
            # evaluation seed after every model is loaded and reset the board.
            random.seed(job["seed"])
            np.random.seed(job["seed"])
            torch.manual_seed(job["seed"])
            torch.cuda.manual_seed_all(job["seed"])
            observations, _ = env.reset(seed=job["seed"])
            tracker = EvalMetricsTracker(env)
            if "trajectory_domain" in job:
                focal = job.get("trajectory_agent", "D-RSSM")
                seat = (job["seat0"], job["seat1"]).index(focal)
                recorder = TrajectoryRecorder(job_dir / "trajectories", num_envs, seat, job["trajectory_domain"])
            previous_actions = torch.zeros(num_envs, 4, device=device)
            is_first = torch.ones(num_envs, dtype=torch.bool, device=device)
            # Optional per-game state log for watching games (job key "record_states": true): seat-0
            # policy observation (sim frame: seat-0 peg 0:4, seat-1 peg 4:8, ball 8:12) before each step.
            state_log = [[] for _ in range(num_envs)] if job.get("record_states") else None
            last_saved = 0
            with tqdm(total=job["games"], desc=job["id"], mininterval=5) as progress:
                while tracker.total_games < job["games"] and simulation_app.is_running():
                    actions = torch.cat(
                        [agent.action(observations, is_first, previous_actions) for agent in agents],
                        dim=-1,
                    )
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Policy produced non-finite actions")
                    # Save policy-frame actions before any in-place frame/scaling wrappers.
                    previous_actions = actions.clone()
                    if recorder is not None:
                        recorder.capture(observations, previous_actions, completed < quotas)
                    if state_log is not None:
                        pol = observations["policy"][:, :12].detach().cpu().numpy()
                        for env_id in range(num_envs):
                            if completed[env_id] < quotas[env_id]:
                                state_log[env_id].append(pol[env_id].copy())
                    observations, _, terminated, truncated, _ = env.step(actions)
                    vector_steps += 1
                    is_first = (terminated | truncated).bool()
                    # Use post-reset obs directly. Never act on a previous game's
                    # terminal image or carry its RSSM state into the next game.
                    tracker.update()
                    accepted = is_first & (completed < quotas)
                    ids = accepted.nonzero(as_tuple=True)[0]
                    if len(ids):
                        tracker.finalize(accepted)
                        env_ids.extend(ids.cpu().tolist())
                        episode_ids.extend(completed[ids].cpu().tolist())
                        end_steps.extend([vector_steps * num_envs] * len(ids))
                        if recorder is not None:
                            for env_id in ids.cpu().tolist():
                                recorder.finish(env_id, int(completed[env_id]))
                        if state_log is not None:
                            (job_dir / "states").mkdir(exist_ok=True)
                            for env_id in ids.cpu().tolist():
                                np.savez_compressed(
                                    job_dir / "states" / f"env{env_id:03d}_game{int(completed[env_id]):03d}.npz",
                                    state=np.stack(state_log[env_id]),
                                    seat0=job["seat0"],
                                    seat1=job["seat1"],
                                    terminated=bool(terminated[env_id]),
                                )
                                state_log[env_id] = []
                        completed[ids] += 1
                        progress.update(len(ids))
                        progress.set_postfix(**tracker.live_postfix(), refresh=False)
                    if tracker.total_games - last_saved >= min(100, job["games"]):
                        save()
                        last_saved = tracker.total_games
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; saving completed games.", flush=True)
    finally:
        try:
            save()
        finally:
            env.close()
    if tracker is not None:
        print("\n".join(tracker.summary_body_lines()))
    return 0 if not interrupted and tracker is not None and tracker.total_games == job["games"] else 130


if __name__ == "__main__":
    raise SystemExit(main())
