"""Shared evaluation builders. Import only after Isaac Lab AppLauncher has started."""

import importlib
import json
import pathlib
import sys

import gymnasium as gym
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
_PROJECT_DIR = pathlib.Path(__file__).resolve().parents[2]
for _candidate in (
    pathlib.Path(_SCRIPT_DIR) / "r2dreamer",
    _PROJECT_DIR.parent.parent / "third_party" / "r2dreamer",
):
    if _candidate.is_dir():
        sys.path.insert(0, str(_candidate))
        break
OmegaConf.register_new_resolver("script_dir", lambda: _SCRIPT_DIR, use_cache=True, replace=True)

import isaaclab_tasks  # noqa: F401
import klask_rl.tasks  # noqa: F401
from checkpoint_loaders import (  # noqa: F401
    _init_ppo_opponent_batch,
    _load_dreamer_agent,
    _load_fast_sac_opponent,
    _load_ppo_opponent,
)
from dreamer_self_play import DreamerSelfPlayWrapper
from env_cfg_utils import apply_camera_size_to_env_cfg
from envs.isaaclab import IsaacLabVecEnv
from isaaclab.sim import RenderCfg
from klask_rl.assets.robots.klask_params import KLASK_PARAMS
from klask_rl.tasks.manager_based.klask_rl.actuator_model import (
    ActuatorModelWrapper,
)
from klask_rl.tasks.manager_based.klask_rl.wrappers import (
    CommandTimingWrapper,
    CommandWallBrakeWrapper,
    KlaskRlAgentOpponentWrapper,
    KlaskRlCollisionAvoidanceWrapper,
    KlaskRlFastSACOpponentWrapper,
    ObservationNoiseWrapper,
    OpponentActionWrapper,
    OwnStateObservationWrapper,
    VelocityScaleWrapper,
    configure_domain_randomization,
)


def _plain(cfg):
    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)


def _enabled(cfg):
    """The config block when it is present and enabled, else None."""
    return cfg if cfg is not None and bool(cfg.get("enable", False)) else None


def _collision_mode(ca_cfg):
    """env.collision_avoidance.mode as train_dreamer.py reads it: "realized" (default) or "command"."""
    mode = str(ca_cfg.get("mode", "realized")) if ca_cfg is not None else "realized"
    if mode not in ("realized", "command"):
        raise ValueError(f"env.collision_avoidance.mode must be 'realized' or 'command', got {mode!r}")
    return mode


def _command_stages(isaac_env, timing_cfg, brake_cfg, pegs=(0, 1)):
    """The rig-like command timing (env.command_timing, inner) and the command-side wall brake
    (env.collision_avoidance.mode "command", outer) on ``pegs``, with train_dreamer.py's arguments and defaults.
    Both sit between the actuator model and VelocityScaleWrapper, as in training (sim-to-real report 2026-10-26)."""
    if timing_cfg is not None:
        t = _plain(timing_cfg)
        isaac_env = CommandTimingWrapper(
            isaac_env,
            hold_prob=float(t.get("hold_prob", 0.0)),
            lag_frac=tuple(float(v) for v in t.get("lag_frac", (0.0, 0.0))),
            gain=tuple(float(v) for v in t.get("gain", (1.0, 1.0))),
            pegs=tuple(pegs),
            spike_prob=float(t.get("spike_prob", 0.0)),
            spike_frac=float(t.get("spike_frac", 0.5)),
        )
    if brake_cfg is not None:
        b = _plain(brake_cfg)
        isaac_env = CommandWallBrakeWrapper(
            isaac_env,
            box_x=tuple(float(v) for v in b.get("box_x", (-0.15, 0.15))),
            box_y=tuple(float(v) for v in b.get("box_y", (-0.20, -0.03))),
            ramp_speed=float(b.get("ramp_speed", 0.68)),
            ramp_distance=float(b.get("ramp_distance", 0.0875)),
            lead_s=float(b.get("lead_s", 0.036)),
            pegs=tuple(pegs),
            pos_offset_mean=tuple(float(v) for v in b.get("pos_offset_mean", (0.0, 0.0))),
            pos_offset_spread=float(b.get("pos_offset_spread", 0.0)),
            after_brake_max_dv=None if b.get("after_brake_max_dv") is None else float(b["after_brake_max_dv"]),
            keepout_center=tuple(float(v) for v in b.get("keepout_center", (0.0, -0.1765))),
            keepout_radius=float(b.get("keepout_radius", 0.0)),
            keepout_dt=float(b.get("keepout_dt", 0.02)),
        )
    return isaac_env


def _load_config(config_path, device):
    """Load a Hydra training config YAML using Hydra's compose API.

    This mirrors train_dreamer.py's @hydra.main approach: it composes defaults
    (e.g. model: size50M), resolves ${now:...} and other Hydra resolvers, and
    applies the device override — all exactly as training does.
    """
    config_path = pathlib.Path(config_path).resolve()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_name=config_path.stem, overrides=[f"device={device}"])
        OmegaConf.resolve(cfg)
    return cfg


def _make_eval_env(
    env_config,
    num_envs,
    episode_length_s=None,
    opponent_type="dreamer",
    opponent_action_method=None,
    obs_noise_stds=None,
    *,
    simulation_app=None,
    tournament=False,
):
    """Create an evaluation env with the appropriate opponent wrapper.

    Simplified wrapper chain (no curriculum/logging, innermost → outermost):
      0. KlaskRlCollisionAvoidanceWrapper (if config.collision_avoidance.enable in mode "realized" —
         innermost; clips world-frame m/s actions near board boundaries)
      1. OpponentActionWrapper — negate opponent actions for coordinate frame
      2. ActuatorModelWrapper (if config.actuator_model.enable — expects m/s)
      2'. CommandTimingWrapper (config.command_timing) and CommandWallBrakeWrapper (collision_avoidance mode
         "command"), as train_dreamer.py (5-bar sim-to-real runs, 2026-10-27)
      3. VelocityScaleWrapper — scales [-1, 1] → m/s; action manager _scale = 1.0
      4. ObservationNoiseWrapper (when any std > 0; noises both 'policy' and
         'opponent' obs keys with independent samples, recomputes extended dims)
      4a. OwnStateObservationWrapper copies (env.own_state_copies, tournament) and ObservationDelayWrapper
      5. Opponent wrapper (emits opponent action in [-1, 1]):
         DreamerSelfPlayWrapper or KlaskRlAgentOpponentWrapper
      6. IsaacLabVecEnv — r2dreamer adapter

    ``env_config.seat_hardware`` (tournament, one hardware block per seat; match_hardware.py) replaces stages
    0-3 by _seat_hardware_chain, where each stage acts on its seat's action columns only.

    ``obs_noise_stds`` is an optional dict with keys ``peg_position_std``,
    ``peg_velocity_std``, ``ball_position_std``, ``ball_velocity_std`` (all in
    m and m/s). Wrapper is skipped when ``None`` or when all stds are zero.

    Returns (vec_env, opponent_wrapper).
    """
    _, task_name = env_config.task.split("_", 1)

    env_cfg_entry = gym.spec(task_name).kwargs["env_cfg_entry_point"]
    if isinstance(env_cfg_entry, str):
        module_name, class_name = env_cfg_entry.rsplit(":", 1)
        env_cfg_class = getattr(importlib.import_module(module_name), class_name)
    else:
        env_cfg_class = env_cfg_entry

    env_cfg = env_cfg_class()
    env_cfg.sim.device = str(env_config.device)

    # When a FastSAC opponent is requested, attach its 18-dim observation
    # group to the env so the env emits obs["fast_sac_opponent"] in the exact
    # layout the SAC actor was trained on. Uses the same ObsTerm functions as
    # FastSACObservationsCfg, so scaling / 180° rotation / peg role-swap match
    # training exactly.
    if opponent_type == "fast_sac":
        from klask_rl.tasks.manager_based.klask_rl.env_cfg.klask_rl_observations_cfg import (
            _FastSACOpponentPolicyCfg,
        )

        env_cfg.observations.fast_sac_opponent = _FastSACOpponentPolicyCfg()

    if tournament:
        from klask_rl.tasks.manager_based.klask_rl.env_cfg.klask_rl_observations_cfg import (
            _FastSACOpponentPolicyCfg,
            _FastSACPlayerPolicyCfg,
        )

        env_cfg.observations.fast_sac_player = _FastSACPlayerPolicyCfg()
        env_cfg.observations.fast_sac_opponent = _FastSACOpponentPolicyCfg()

    # Mirror train_dreamer.py: apply ball reset position override from YAML.
    # Without this, the env uses KLASK_PARAMS defaults which put ~90% of resets
    # in the player's half, causing a strong structural win-rate asymmetry.
    ball_reset_x = getattr(env_config, "ball_reset_position_x", None)
    ball_reset_y = getattr(env_config, "ball_reset_position_y", None)
    if ball_reset_x is not None and hasattr(env_cfg, "ball_reset_position_x"):
        env_cfg.ball_reset_position_x = tuple(ball_reset_x)
        env_cfg.ball_reset_position_y = tuple(ball_reset_y)
        env_cfg.events.reset_ball_position.params["pose_range"]["x"] = env_cfg.ball_reset_position_x
        env_cfg.events.reset_ball_position.params["pose_range"]["y"] = env_cfg.ball_reset_position_y

    # Board background image (env.background_path; as train_dreamer.py).
    _bg = getattr(env_config, "background_path", None)
    if _bg and hasattr(env_cfg, "background_path"):
        from klask_rl.tasks.manager_based.klask_rl.klask_rl_env_cfg import resolve_background_path

        env_cfg.background_path = resolve_background_path(str(_bg))

    sim_dt = getattr(env_config, "sim_dt", None)
    if sim_dt is not None:
        env_cfg.sim.dt = float(sim_dt)

    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.decimation = int(env_config.decimation)
    env_cfg.seed = int(env_config.seed)
    env_cfg.episode_length_s = float(episode_length_s or env_config.episode_length_s)
    env_cfg.sim.render = RenderCfg(antialiasing_mode="Off")

    # --- Camera resolution & padding derived from env.size ---
    apply_camera_size_to_env_cfg(env_cfg, getattr(env_config, "size", None))

    # Reachable ball starts (2026-10-07): never inside the band around the midline that neither peg can reach.
    ball_min_abs_y = getattr(env_config, "ball_reset_min_abs_y", None)
    if ball_min_abs_y is not None and hasattr(env_cfg.events, "reset_ball_position"):
        from klask_rl.tasks.manager_based.klask_rl.utils_manager_based import reset_ball_outside_midline_band

        env_cfg.events.reset_ball_position.func = reset_ball_outside_midline_band
        env_cfg.events.reset_ball_position.params["min_abs_y"] = float(ball_min_abs_y)

    # Null out disabled termination terms.
    terminations_cfg = getattr(env_config, "terminations", None)
    if terminations_cfg is not None and hasattr(env_cfg, "terminations"):
        term_dict = (
            OmegaConf.to_container(terminations_cfg, resolve=True)
            if OmegaConf.is_config(terminations_cfg)
            else dict(terminations_cfg)
        )
        for term, active in term_dict.items():
            if not active and hasattr(env_cfg.terminations, term):
                setattr(env_cfg.terminations, term, None)

    # New-recipe match geometry (2026-11-18, env.eval_train_geometry, set by run_tournament.py's `train_geometry`
    # option; off by default): the goal holes at env.goal_hole_y, moved in the same terms as train_dreamer.py does.
    # Without it the evaluation env keeps the KLASK_PARAMS holes (0.17), as every existing match.
    _eval_hole_y = float(KLASK_PARAMS["opponent_goal"][1])
    if bool(getattr(env_config, "eval_train_geometry", False)):
        _hy = getattr(env_config, "goal_hole_y", None)
        if _hy is None:
            raise ValueError("env.eval_train_geometry needs env.goal_hole_y (the training holes)")
        from klask_rl.tasks.manager_based.klask_rl.board_geometry import move_goal_holes

        _eval_hole_y = abs(float(_hy))
        move_goal_holes(env_cfg, _eval_hole_y)

    # Sim-fidelity options (env.serve_reset, env.ball_physics; off unless enabled), as train_dreamer.py. The evaluation
    # env keeps the goal holes at KLASK_PARAMS (it does not apply env.goal_hole_y) unless env.eval_train_geometry, so the
    # serve uses those.
    if any(_enabled(getattr(env_config, key, None)) is not None for key in ("serve_reset", "ball_physics")):
        from klask_rl.tasks.manager_based.klask_rl.sim_fidelity import apply_sim_fidelity_cfg

        apply_sim_fidelity_cfg(env_cfg, env_config, goal_y=_eval_hole_y)

    # Configure domain randomization events from YAML BEFORE env construction.
    _dr_cfg_raw = getattr(env_config, "domain_randomization", None)
    _dr_dict = (
        OmegaConf.to_container(_dr_cfg_raw, resolve=True)
        if _dr_cfg_raw is not None and OmegaConf.is_config(_dr_cfg_raw)
        else _dr_cfg_raw
    )
    configure_domain_randomization(env_cfg, _dr_dict)

    # Sys-ID new recipe (2026-11-18; off unless enabled): env.board_geometry and env.goal_model, as train_dreamer.py.
    # The evaluation env keeps the goal holes at KLASK_PARAMS (0.17); the goal model uses whatever holes the terms name.
    _board_cfg = None
    if _enabled(getattr(env_config, "board_geometry", None)) is not None:
        from klask_rl.tasks.manager_based.klask_rl.board_geometry import apply_board_geometry_cfg

        _board_cfg = apply_board_geometry_cfg(env_cfg, env_config)
    _goal_model_cfg = None
    if _enabled(getattr(env_config, "goal_model", None)) is not None:
        from klask_rl.tasks.manager_based.klask_rl.goal_model import apply_goal_model_cfg

        _goal_model_cfg = apply_goal_model_cfg(env_cfg, env_config)
    # Table tilt (env.table_tilt, as train_dreamer.py; off unless enabled).
    if _enabled(getattr(env_config, "table_tilt", None)) is not None:
        from klask_rl.tasks.manager_based.klask_rl.table_tilt import apply_table_tilt_cfg

        apply_table_tilt_cfg(env_cfg, env_config)

    # Biscuits (env.biscuits, off by default; as train_dreamer.py). The evaluation env keeps the KLASK_PARAMS holes
    # (unless env.eval_train_geometry) and gives no rewards (rule weight 0); the rule's terminations biscuits_lost /
    # biscuits_won end the game.
    from klask_rl.tasks.manager_based.klask_rl.biscuits import apply_biscuits_cfg, biscuits_block

    if biscuits_block(env_config) is not None:
        apply_biscuits_cfg(env_cfg, env_config, None, hole_y=_eval_hole_y,
                           step_dt=float(env_cfg.sim.dt) * int(env_cfg.decimation), goal_weight=0.0)

    # --- Create base env ---
    isaac_env = gym.make(task_name, cfg=env_cfg)
    if _board_cfg is not None:
        from klask_rl.tasks.manager_based.klask_rl.board_geometry import install_board_geometry

        install_board_geometry(isaac_env.unwrapped, _board_cfg)
    if _goal_model_cfg is not None:
        from klask_rl.tasks.manager_based.klask_rl.goal_model import install_goal_model

        install_goal_model(isaac_env.unwrapped, _goal_model_cfg)

    # Tournament matches with each seat on its own agent's hardware (match_hardware.py, per_agent) carry one
    # block per seat in env.seat_hardware instead of the shared keys; _seat_hardware_chain builds that chain.
    seat_hardware = getattr(env_config, "seat_hardware", None)

    # max_velocity is needed by both KlaskRlCollisionAvoidanceWrapper (below)
    # and VelocityScaleWrapper (further down), so look it up once up front.
    max_velocity = getattr(env_config, "max_velocity", None)
    if max_velocity is None and seat_hardware is None:
        raise ValueError("env_config.max_velocity is required; VelocityScaleWrapper needs it to scale [-1, 1] → m/s.")

    # --- Action manager scale = 1.0 (pass-through, m/s in → m/s out) ---
    # Velocity scaling is done by VelocityScaleWrapper below so that the
    # actuator model sees commands in m/s (matching its training units).
    action_mgr = isaac_env.unwrapped.action_manager
    for term in action_mgr._terms.values():
        term._scale = 1.0

    # Magnet-peg backlash (env.magnet_backlash; as train_dreamer.py: innermost, world frame).
    _mb_cfg = _enabled(getattr(env_config, "magnet_backlash", None))
    if _mb_cfg is not None:
        if seat_hardware is not None:
            raise ValueError("env.magnet_backlash is not supported with per-seat hardware (env.seat_hardware)")
        from klask_rl.tasks.manager_based.klask_rl.wrappers import MagnetBacklashWrapper

        isaac_env = MagnetBacklashWrapper(
            isaac_env, d_range=tuple(float(v) for v in _mb_cfg.get("d_range", (0.0025, 0.0045)))
        )

    if seat_hardware is not None:
        isaac_env = _seat_hardware_chain(isaac_env, env_config, seat_hardware, env_cfg.sim.device)
    else:
        # --- 0. Collision avoidance (world-frame m/s clipping; innermost gym wrapper) ---
        # Mirrors train_dreamer.py: sits inside OpponentActionWrapper so it sees
        # world-frame actions (after opponent dim negation) for both player and opponent.
        ca_cfg = getattr(env_config, "collision_avoidance", None)
        ca_mode = _collision_mode(ca_cfg)
        if _enabled(ca_cfg) is not None and ca_mode == "realized":
            isaac_env = KlaskRlCollisionAvoidanceWrapper(isaac_env, max_vel=float(max_velocity))

        # InitializationWrapper is intentionally skipped at inference. Its _step
        # counter would start at 0 and select the EARLY curriculum phase, while a
        # converged agent saw the FINAL phase at end of training. Leaving
        # _init_velocity_speed unset makes reset_player_velocity_toward_ball a
        # no-op (utils_manager_based.py:363-365), matching converged-training env.

        # --- 1. Opponent action frame transform ---
        isaac_env = OpponentActionWrapper(isaac_env)

        # --- 2. Actuator model wrapper (expects m/s commands) ---
        actuator_cfg = getattr(env_config, "actuator_model", None)
        lag_cfg = getattr(env_config, "actuator_lag", None)
        if actuator_cfg is not None and actuator_cfg.enable:
            if lag_cfg is not None and lag_cfg.enable:  # as train_dreamer.py: never both
                raise ValueError("actuator_model and actuator_lag are alternatives; enable only one")
            isaac_env = ActuatorModelWrapper(isaac_env, device=env_cfg.sim.device, model_file=actuator_cfg.checkpoint)
        elif lag_cfg is not None and lag_cfg.enable:
            # Parametric surrogate (v2-like hardware), same arguments and wrapper position as train_dreamer.py.
            from klask_rl.tasks.manager_based.klask_rl.actuator_model.actuator_lag import ActuatorLagWrapper

            isaac_env = ActuatorLagWrapper(isaac_env, dead_time_s=lag_cfg.dead_time_s, tau_s=lag_cfg.tau_s)

        # --- 2'. Rig-like command timing and the command-side wall brake (as train_dreamer.py) ---
        isaac_env = _command_stages(
            isaac_env,
            _enabled(getattr(env_config, "command_timing", None)),
            _enabled(ca_cfg) if ca_mode == "command" else None,
        )

        # --- 3. Velocity scaling: [-1, 1] → [-max_velocity, max_velocity] m/s ---
        max_acceleration = getattr(env_config, "max_acceleration", None)
        _act_space = isaac_env.unwrapped.single_action_space
        _vel_limits = str(getattr(env_config, "velocity_limits", "per_axis") or "per_axis")
        if _vel_limits not in ("per_axis", "vector"):
            raise ValueError(f"env.velocity_limits must be 'per_axis' or 'vector', got {_vel_limits!r}")
        isaac_env = VelocityScaleWrapper(
            isaac_env,
            max_velocity=float(max_velocity),
            max_acceleration=None if max_acceleration is None else float(max_acceleration),
            num_envs=int(isaac_env.unwrapped.num_envs),
            action_dim=int(_act_space.shape[0]),
            device=isaac_env.unwrapped.device,
            vector_limits=_vel_limits == "vector",
        )

    # --- 4. Observation noise (any opponent type, when any std > 0) ---
    # Mirrors train_klask.py's wrapper position: noise is applied to both the
    # 'policy' and 'opponent' obs keys before either model reads them. The
    # extended obs dims are recomputed from the noisy base positions inside
    # the wrapper. Skipped entirely when all stds are zero.
    if obs_noise_stds is not None and any(v > 0.0 for v in obs_noise_stds.values()):
        isaac_env = ObservationNoiseWrapper(
            isaac_env,
            peg_position_std=float(obs_noise_stds["peg_position_std"]),
            peg_velocity_std=float(obs_noise_stds["peg_velocity_std"]),
            ball_position_std=float(obs_noise_stds["ball_position_std"]),
            ball_velocity_std=float(obs_noise_stds["ball_velocity_std"]),
            own_goal=KLASK_PARAMS["player_goal"],
            other_goal=KLASK_PARAMS["opponent_goal"],
        )

    # --- 4b. Camera latency (env.observation_delay; as train_dreamer.py: outside the hardware chain, inside the
    #         opponent wrappers, so both seats see the delayed observations) ---
    # Encoder own-state copies (env.own_state_copies, set by run_tournament.py when an agent was trained with
    # env.own_state_only or env.action_mode position_velocity): each seat's own peg [x, y, vx, vy] as the rig's
    # encoders give it, in extra keys that the delay skips. "true_keys": exact (the position + velocity actions'
    # feedback, as in training); "encoder": with the own-state run's encoder-like errors. obs["policy"] /
    # obs["opponent"] keep the full, delayed state for the other agents.
    copies_cfg = getattr(env_config, "own_state_copies", None)
    undelayed = []
    if copies_cfg is not None:
        isaac_env = OwnStateObservationWrapper(isaac_env, out_keys=list(copies_cfg.true_keys))
        undelayed += list(copies_cfg.true_keys)
        enc = getattr(copies_cfg, "encoder", None)
        if enc is not None:
            isaac_env = OwnStateObservationWrapper(
                isaac_env,
                out_keys=list(enc["keys"]),
                vel_lag_frac=float(enc.get("vel_lag_frac", 0.0)),
                vel_noise_std=float(enc.get("vel_noise_std", 0.0)),
                pos_bias=float(enc.get("pos_bias", 0.0)),
                pos_noise_std=float(enc.get("pos_noise_std", 0.0)),
            )
            undelayed += list(enc["keys"])

    delay_cfg = getattr(env_config, "observation_delay", None)
    if delay_cfg is not None and getattr(delay_cfg, "enable", False):
        from klask_rl.tasks.manager_based.klask_rl.wrappers import ObservationDelayWrapper

        isaac_env = ObservationDelayWrapper(
            isaac_env,
            min_steps=int(delay_cfg.min_steps),
            max_steps=int(delay_cfg.max_steps),
            freeze_prob=float(getattr(delay_cfg, "freeze_prob", 0.0)),
            freeze_steps=int(getattr(delay_cfg, "freeze_steps", 0)),
            keys=list(delay_cfg.delayed_keys) if getattr(delay_cfg, "delayed_keys", None) else None,
            step_probs=list(delay_cfg.step_probs) if getattr(delay_cfg, "step_probs", None) else None,
            skip_keys=undelayed,
        )

    if tournament:
        # Both seats are driven by the tournament runner. Keep the 4D action
        # space and the ordinary post-reset observations from gym.step().
        return isaac_env, None

    # --- 5. Opponent wrapper ---
    if opponent_type == "dreamer":
        opponent_wrapper = DreamerSelfPlayWrapper(
            isaac_env,
            eval_mode=True,
            opponent_action_method=opponent_action_method,
        )
    elif opponent_type == "ppo":
        opponent_wrapper = KlaskRlAgentOpponentWrapper(isaac_env, is_deterministic=True)
    elif opponent_type == "fast_sac":
        opponent_wrapper = KlaskRlFastSACOpponentWrapper(isaac_env, is_deterministic=True)
    else:
        raise ValueError(f"Unknown opponent type: {opponent_type}")
    isaac_env = opponent_wrapper

    # --- 6. IsaacLabVecEnv adapter ---
    vec_env = IsaacLabVecEnv(isaac_env, simulation_app=simulation_app)

    return vec_env, opponent_wrapper


def _seat_hardware_chain(isaac_env, env_config, seat_hardware, device):
    """The actuation chain with each seat on its own hardware block (tournament ``env.seat_hardware``).

    Action layout (tournament worker): columns 0:2 = seat 0 (Peg_1, observation key "policy"), columns 2:4 = seat 1
    (Peg_2, key "opponent"; in its own 180-degree-rotated frame until OpponentActionWrapper). Same wrappers in the
    same order as the shared chain in _make_eval_env, but every stage acts only on the columns of the seats whose
    block enables it, with that seat's parameters. Each seat's columns therefore equal what the shared chain gives
    when both seats carry that seat's block (tests: scripts/tournament/tests/test_seat_hardware.py):

      0. KlaskRlCollisionAvoidanceWrapper  pegs of the seats with collision_avoidance (mode "realized"), each ramp
                                           at its seat's max_velocity
      1. OpponentActionWrapper
      2. ActuatorLagWrapper                columns of the seats with actuator_lag (one wrapper per distinct setting)
      2. ActuatorModelWrapper              pegs of the seats with actuator_model (one wrapper per checkpoint and
                                           place). Seats without command stages: directly inside
                                           VelocityScaleWrapper as in the v1 chain: it writes the model outputs into
                                           VelocityScaleWrapper's command tensor in place, which then keeps them as
                                           that seat's previous velocity, exactly as on v1. Seats with command stages
                                           (below): inside those, as train_dreamer.py builds them; the stages pass a
                                           new tensor down, so VelocityScaleWrapper keeps that seat's previous
                                           COMMAND, as in the 5-bar sim-to-real training
      2'. CommandTimingWrapper             pegs of the seats with command_timing (one wrapper per distinct setting)
      2'. CommandWallBrakeWrapper          pegs of the seats with collision_avoidance mode "command" (the same)
      3. VelocityScaleWrapper              per-column max_velocity and max_acceleration
    """
    hardware_keys = (
        "max_velocity", "max_acceleration", "actuator_model", "actuator_lag", "collision_avoidance", "command_timing",
        "velocity_limits",
    )
    if any(getattr(env_config, key, None) is not None for key in hardware_keys):
        raise ValueError("env.seat_hardware replaces the shared hardware keys; the env config must not set both")
    if len(seat_hardware) != 2:
        raise ValueError(f"env.seat_hardware needs one block per seat (2), got {len(seat_hardware)}")

    def enabled(block, key):
        entry = getattr(block, key, None)
        return entry if entry is not None and bool(getattr(entry, "enable", False)) else None

    seats = []
    for index, block in enumerate(seat_hardware):
        if str(getattr(block, "velocity_limits", "per_axis") or "per_axis") != "per_axis":
            # Not built yet: per-column VelocityScaleWrapper has no vector caps (the shared chain has).
            raise NotImplementedError(f"Seat {index}: env.velocity_limits {block.velocity_limits!r} with per-seat hardware")
        if getattr(block, "max_velocity", None) is None:
            raise ValueError(f"env.seat_hardware[{index}].max_velocity is required")
        model, lag = enabled(block, "actuator_model"), enabled(block, "actuator_lag")
        if model is not None and lag is not None:  # as train_dreamer.py: never both
            raise ValueError(f"Seat {index}: actuator_model and actuator_lag are alternatives; enable only one")
        acceleration = getattr(block, "max_acceleration", None)
        collision = enabled(block, "collision_avoidance")
        command = collision is not None and _collision_mode(collision) == "command"
        timing = enabled(block, "command_timing")
        seats.append(
            {
                "max_velocity": float(block.max_velocity),
                "max_acceleration": None if acceleration is None else float(acceleration),
                "model": model,
                "lag": lag,
                "collision": collision is not None and not command,
                "brake": collision if command else None,
                "timing": timing,
                "inner_model": command or timing is not None,
            }
        )
    columns = (slice(0, 2), slice(2, 4))

    # --- 0. Collision avoidance (world frame), each peg's ramp at its seat's speed limit ---
    clipped = tuple(index for index, seat in enumerate(seats) if seat["collision"])
    if clipped:
        isaac_env = KlaskRlCollisionAvoidanceWrapper(
            isaac_env, max_vel=tuple(seat["max_velocity"] for seat in seats), pegs=clipped
        )

    # --- 1. Opponent action frame transform ---
    isaac_env = OpponentActionWrapper(isaac_env)

    # --- 2. Actuator lag (the v2 stand-in) on the lag seats' columns ---
    lagged = {}
    for index, seat in enumerate(seats):
        if seat["lag"] is not None:
            lagged.setdefault((float(seat["lag"].dead_time_s), float(seat["lag"].tau_s)), []).append(index)
    if lagged:
        from klask_rl.tasks.manager_based.klask_rl.actuator_model.actuator_lag import ActuatorLagWrapper

        for (dead_time, tau), indices in lagged.items():
            span = slice(0, 4) if len(indices) == 2 else columns[indices[0]]
            isaac_env = ActuatorLagWrapper(isaac_env, dead_time_s=dead_time, tau_s=tau, columns=span)

    # --- 2. Learned actuator model on the model seats' pegs: inside the command stages for the seats that have
    #        them, directly inside VelocityScaleWrapper for the others ---
    modelled = {}
    for index, seat in enumerate(seats):
        if seat["model"] is not None:
            modelled.setdefault((str(seat["model"].checkpoint), seat["inner_model"]), []).append(index)
    for (checkpoint, inner), pegs in modelled.items():
        if inner:
            isaac_env = ActuatorModelWrapper(isaac_env, device=device, model_file=checkpoint, pegs=tuple(pegs))

    # --- 2'. Command timing (inner), then the command-side wall brake, each on its seats' pegs ---
    for stage in ("timing", "brake"):
        groups = {}
        for index, seat in enumerate(seats):
            if seat[stage] is not None:
                groups.setdefault(json.dumps(_plain(seat[stage]), sort_keys=True), []).append(index)
        for setting, pegs in groups.items():
            cfg = json.loads(setting)
            isaac_env = _command_stages(
                isaac_env, cfg if stage == "timing" else None, cfg if stage == "brake" else None, pegs=tuple(pegs)
            )

    for (checkpoint, inner), pegs in modelled.items():
        if not inner:
            isaac_env = ActuatorModelWrapper(isaac_env, device=device, model_file=checkpoint, pegs=tuple(pegs))

    # --- 3. Velocity scaling, per column ---
    action_dim = int(isaac_env.unwrapped.single_action_space.shape[0])
    if action_dim != 4:
        raise ValueError(f"Per-seat hardware expects the 4-column two-seat action, got {action_dim}")
    return VelocityScaleWrapper(
        isaac_env,
        max_velocity=[seat["max_velocity"] for seat in seats for _ in range(2)],
        max_acceleration=[seat["max_acceleration"] for seat in seats for _ in range(2)],
        num_envs=int(isaac_env.unwrapped.num_envs),
        action_dim=action_dim,
        device=isaac_env.unwrapped.device,
    )
