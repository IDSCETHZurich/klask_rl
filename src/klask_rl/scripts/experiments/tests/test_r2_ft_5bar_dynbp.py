"""CPU tests of the 5-bar fine-tune of the pixel R2 pilot v2 with dynamics backpropagation (branch r2-ft-5bar-dynbp,
2026-10-18): r2_pfsp_v2/exact_dynbp_s0 at 2,000,000 steps, a joint ramp over 200k steps of the speed limits
(0.4 -> 0.7 m/s, 10 -> 15 m/s^2) and of the learned actuator response (v1 network -> 5-bar network seed 4, blended), then
the 5-bar held, 500k steps in all. Covered: the actuator blend (ActuatorModelWrapper.blend_from_model_file), the schedule
with actuator_from, the REAL train_dreamer._make_env chain around a fake simulator (blend weight follows the trainer step,
also after a restart), the composed config versus exact_dynbp_s0's saved config, the real source checkpoint (step, and
that it loads into the composed agent), the launcher (DRY_RUN). No GPU, no Isaac Sim. In the Isaac Lab container, from a
code copy:

    cd <code directory> && CUDA_VISIBLE_DEVICES="" /workspace/isaaclab/_isaac_sim/python.sh -m pytest -q -s \\
        scripts/experiments/tests/test_r2_ft_5bar_dynbp.py

Tests that need the composed Hydra config (scripts/dreamer/r2dreamer/configs, present in the container copies), the
actuator networks or the real exact_dynbp_s0 files (read only) are skipped where missing.
"""

import ast
import functools
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

gym = pytest.importorskip("gymnasium")
from omegaconf import OmegaConf  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]  # .../src/klask_rl or the /opt code copy
SCRIPTS = ROOT / "scripts"
DREAMER = SCRIPTS / "dreamer"
TASK = ROOT / "source/klask_rl/klask_rl/tasks/manager_based/klask_rl"
CONFIG_NAME = "config-sprite-r2-pfsp-eff-v2-5bar-dynbp-ft"
CONFIG = DREAMER / f"{CONFIG_NAME}.yaml"
LAUNCHER = SCRIPTS / "experiments/run_scripts/r2_ft_5bar_dynbp_run.sh"
SOURCE_RUN = ROOT / "logs/dreamer/training/r2_pfsp_v2/exact_dynbp_s0"  # read only
SOURCE_CKPT = SOURCE_RUN / "checkpoint_2000000.pt"
START, RAMP_END, END = 2_000_000, 2_200_000, 2_500_000
ACT = ROOT / "logs/actuator_model/data"
V1_NET = ACT / "new/checkpoints/model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon3_with_states_train_seed0.pt"
FIVEBAR_NET = (ACT / "5bar_all_20261017/checkpoints/"
               "model_data_odrive_new_estimator_history_10_interval_0.02_delay_0.0_horizon3_with_states_train_seed4.pt")
sys.path.insert(0, str(DREAMER))

from run_init import check_finetune_checkpoint, checkpoint_step  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HW = _load(TASK / "wrappers/hardware_schedule_wrapper.py", "klask_hardware_schedule_wrapper_5bar")
PARAMS_MOD = _load(ROOT / "source/klask_rl/klask_rl/assets/robots/klask_params.py", "klask_params_5bar")


def _actuator_module(monkeypatch):
    for name in ("klask_rl", "klask_rl.assets"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    robots = ModuleType("klask_rl.assets.robots")
    robots.klask_params = PARAMS_MOD
    monkeypatch.setitem(sys.modules, "klask_rl.assets.robots", robots)
    monkeypatch.setitem(sys.modules, "klask_rl.assets.robots.klask_params", PARAMS_MOD)
    return _load(TASK / "actuator_model/actuator_model.py", "klask_actuator_model_5bar")


def _nets_or_tmp(tmp_path, act):
    """The two real actuator networks (container paths), else two random networks of the same shape."""
    if V1_NET.is_file() and FIVEBAR_NET.is_file():
        return str(V1_NET), str(FIVEBAR_NET)
    paths = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        net = act.ActuatorNetwork(38, 2, 64)
        p = tmp_path / f"net{seed}.pt"
        torch.save(net.state_dict(), p)
        paths.append(str(p))
    return tuple(paths)


def _launcher_overrides(gpu=3, logdir="/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2/ft_5bar_dynbp"):
    """The Hydra overrides r2_ft_5bar_dynbp_run.sh passes (default START / RAMP / RUN)."""
    return [
        "wandb_name=r2_pfsp_v2_ft_5bar_dynbp", f"logdir={logdir}", f"device=cuda:{gpu}", f"sim_device=cuda:{gpu}",
        f"train_devices=[cuda:{gpu}]", "micro_batch_size=10", f"env.steps={END}", "opponent_separation.enabled=true",
        "model.imag_opponent_recompute=true", "model.actor_grad=dynamics",
        f"finetune_from.checkpoint={logdir}/init/exact_dynbp_s0_2m.pt", f"finetune_from.expect_step={START}",
        "finetune_from.source=/workspace/klask_rl/logs/dreamer/training/r2_pfsp_v2/exact_dynbp_s0/checkpoint_2000000.pt",
        f"env.hardware_schedule.steps=[{START},{RAMP_END}]",
    ]


def _compose(overrides):
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if not (DREAMER / "r2dreamer/configs/model/size50M.yaml").is_file():
        pytest.skip("scripts/dreamer/r2dreamer/configs missing (run from a container code copy)")
    OmegaConf.register_new_resolver("script_dir", lambda: str(DREAMER), use_cache=True, replace=True)
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(DREAMER), version_base=None):
            return compose(config_name=CONFIG_NAME, overrides=list(overrides))
    finally:
        GlobalHydra.instance().clear()
        del hydra


# =====================================================================================================================
# 1. The actuator blend
# =====================================================================================================================


class OneStepEnv(gym.Env):
    """Peg velocity commands in, the commanded velocities back as the measured peg velocities (no physics)."""

    def __init__(self, num_envs=3):
        self.num_envs = num_envs
        self.received = []
        self.last = torch.zeros(num_envs, 4)

    @property
    def unwrapped(self):
        return self

    def _obs(self):
        policy = torch.zeros(self.num_envs, 20)
        policy[:, 2:4] = self.last[:, 0:2]
        opponent = torch.zeros(self.num_envs, 20)
        opponent[:, 2:4] = self.last[:, 2:4]
        return {"policy": policy, "opponent": opponent}

    def reset(self, *args, **kwargs):
        self.last = torch.zeros(self.num_envs, 4)
        return self._obs(), {}

    def step(self, actions):
        self.received.append(actions.clone())
        self.last = actions.clone()
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._obs(), torch.zeros(self.num_envs), done, done.clone(), {}


def _rollout(wrapper, commands, weight=None):
    wrapper.reset()
    out = []
    for c in commands:
        if weight is not None:
            wrapper.set_blend_from_weight(weight)
        wrapper.step(c.clone())
        out.append(wrapper.env.received[-1])
    return torch.stack(out)


def _commands(steps=40, num_envs=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.rand(num_envs, 4, generator=g) * 2 - 1) * 0.7 for _ in range(steps)]


def test_blend_endpoints_are_exactly_each_network(monkeypatch, tmp_path):
    act = _actuator_module(monkeypatch)
    v1, fivebar = _nets_or_tmp(tmp_path, act)
    cmds = _commands()
    pure_5bar = _rollout(act.ActuatorModelWrapper(OneStepEnv(), device="cpu", model_file=fivebar), cmds)
    pure_v1 = _rollout(act.ActuatorModelWrapper(OneStepEnv(), device="cpu", model_file=v1), cmds)
    blend = functools.partial(act.ActuatorModelWrapper, device="cpu", model_file=fivebar, blend_from_model_file=v1)
    w0 = _rollout(blend(OneStepEnv()), cmds, weight=0.0)  # 0 = the end network (5-bar) only
    w1 = _rollout(blend(OneStepEnv()), cmds, weight=1.0)  # 1 = the start network (v1) only
    assert torch.equal(w0, pure_5bar) and torch.equal(w1, pure_v1)
    assert not torch.allclose(pure_5bar, pure_v1)  # the two networks really differ
    fresh = blend(OneStepEnv())
    assert fresh.blend_from_weight == 1.0  # built on the start hardware until the schedule sets the weight
    with pytest.raises(ValueError, match="no blend_from_model_file"):
        act.ActuatorModelWrapper(OneStepEnv(), device="cpu", model_file=fivebar).set_blend_from_weight(0.5)


def test_blend_in_between_is_the_mix_of_both_networks_on_the_same_inputs(monkeypatch, tmp_path):
    act = _actuator_module(monkeypatch)
    v1, fivebar = _nets_or_tmp(tmp_path, act)
    w = act.ActuatorModelWrapper(OneStepEnv(), device="cpu", model_file=fivebar, blend_from_model_file=v1)
    w.reset()
    for c in _commands(steps=12):
        w.set_blend_from_weight(0.3)
        # The inputs the wrapper will use this step (shared by both networks): shifted command history + new command.
        cb1 = torch.cat([c[:, :2], w.command_buffer_1[:, :-2]], dim=1)
        expected = 0.7 * w.model(cb1, w.state_buffer_1) + 0.3 * w.model_from(cb1, w.state_buffer_1)
        w.step(c.clone())
        torch.testing.assert_close(w.env.received[-1][:, :2], expected, atol=1e-6, rtol=0)
    w.set_blend_from_weight(1.7)
    assert w.blend_from_weight == 1.0
    w.set_blend_from_weight(-2)
    assert w.blend_from_weight == 0.0


def test_without_blend_the_wrapper_is_unchanged(monkeypatch, tmp_path):
    """Regression: a wrapper built without blend_from_model_file gives exactly model(commands, states)."""
    act = _actuator_module(monkeypatch)
    _, fivebar = _nets_or_tmp(tmp_path, act)
    w = act.ActuatorModelWrapper(OneStepEnv(), device="cpu", model_file=fivebar)
    assert w.model_from is None
    w.reset()
    for c in _commands(steps=8):
        cb1 = torch.cat([c[:, :2], w.command_buffer_1[:, :-2]], dim=1)
        cb2 = torch.cat([c[:, 2:], w.command_buffer_2[:, :-2]], dim=1)
        e1, e2 = w.model(cb1, w.state_buffer_1), w.model(cb2, w.state_buffer_2)
        w.step(c.clone())
        assert torch.equal(w.env.received[-1][:, :2], e1) and torch.equal(w.env.received[-1][:, 2:], e2)


# =====================================================================================================================
# 2. The schedule
# =====================================================================================================================


def _config_schedule():
    env = OmegaConf.load(CONFIG).env
    block = OmegaConf.to_container(env.hardware_schedule, resolve=True)
    return HW.HardwareSchedule.from_config(block, env.max_velocity, env.max_acceleration), env


def test_config_block_is_the_specified_ramp():
    schedule, env = _config_schedule()
    assert (schedule.start_step, schedule.end_step) == (START, RAMP_END)
    assert schedule.max_velocity == (0.4, 0.7) and schedule.max_acceleration == (10.0, 15.0)
    assert env.max_velocity == 0.7 and env.max_acceleration == 15.0  # the hardware the run ends on (tournaments)
    assert env.actuator_model.enable is True and env.actuator_lag.enable is False
    assert env.actuator_model.checkpoint.endswith("5bar_all_20261017/checkpoints/" + FIVEBAR_NET.name)
    assert schedule.actuator_from.endswith("data/new/checkpoints/" + V1_NET.name)
    assert env.collision_avoidance.enable is True and env.steps == END


@pytest.mark.parametrize(
    "step, v, a, p",
    [
        (0, 0.4, 10.0, 0.0),
        (START, 0.4, 10.0, 0.0),  # the fine-tune's first step: v1 speed, v1 network
        (START + 16, 0.4 + 0.3 * 16 / 200_000, 10.0 + 5 * 16 / 200_000, 16 / 200_000),
        (START + 50_000, 0.475, 11.25, 0.25),
        (START + 100_000, 0.55, 12.5, 0.5),  # middle
        (START + 150_000, 0.625, 13.75, 0.75),
        (RAMP_END, 0.7, 15.0, 1.0),  # end of the ramp: pure 5-bar
        (RAMP_END + 16, 0.7, 15.0, 1.0),
        (END, 0.7, 15.0, 1.0),
    ],
)
def test_schedule_values(step, v, a, p):
    schedule, _ = _config_schedule()
    got_v, got_a = schedule.values(step)
    assert got_v == pytest.approx(v, abs=1e-12) and got_a == pytest.approx(a, abs=1e-9)
    assert schedule.progress(step) == pytest.approx(p, abs=1e-12)


def test_schedule_validation():
    ok = {"enable": True, "steps": [10, 20], "max_velocity": [0.4, 0.7], "max_acceleration": [10.0, 15.0]}
    plain = HW.HardwareSchedule.from_config(ok, 0.7, 15.0)
    assert plain.actuator_from is None and "actuator blend" not in plain.describe()
    blended = HW.HardwareSchedule.from_config({**ok, "actuator_from": "/x/v1.pt"}, 0.7, 15.0)
    assert blended.actuator_from == "/x/v1.pt" and "actuator blend from /x/v1.pt" in blended.describe()
    assert HW.HardwareSchedule.from_config({**ok, "actuator_from": None}, 0.7, 15.0).actuator_from is None


# =====================================================================================================================
# 3. The REAL training env chain (train_dreamer._make_env) around a fake simulator
# =====================================================================================================================


class FakeSim(gym.Env):
    """Stands in for gym.make(task, cfg=env_cfg): peg velocity commands (m/s, world frame) in, fixed peg positions out
    (mid-board, outside every collision-avoidance zone in x), measured velocities = the commands."""

    def __init__(self, cfg=None, render_mode=None, **kwargs):
        self.cfg = cfg
        self.num_envs = cfg.scene.num_envs
        self.device = "cpu"
        self.step_dt = cfg.decimation * cfg.sim.dt
        self.single_action_space = gym.spaces.Box(-1, 1, (4,))
        self.action_manager = SimpleNamespace(_terms={"pegs": SimpleNamespace(_scale=0.4)})
        self.received = []
        self.last = torch.zeros(self.num_envs, 4)
        FakeSim.last_env = self

    @property
    def unwrapped(self):
        return self

    def _obs(self):
        policy = torch.zeros(self.num_envs, 20)
        policy[:, 0:2] = torch.tensor((0.0, -0.115))
        policy[:, 2:4] = self.last[:, 0:2]
        policy[:, 4:6] = torch.tensor((0.0, 0.115))
        return {"policy": policy, "opponent": policy.clone()}

    def reset(self, *args, **kwargs):
        return self._obs(), {}

    def step(self, actions):
        self.received.append(actions.clone())
        self.last = actions.clone()
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._obs(), torch.zeros(self.num_envs), done, done.clone(), {}


class FakeEnvCfg:
    def __init__(self):
        self.sim = SimpleNamespace(device="cpu", dt=0.005, render=None)
        self.scene = SimpleNamespace(num_envs=2)
        self.observations = SimpleNamespace()
        self.events = SimpleNamespace(reset_ball_position=SimpleNamespace(params={"pose_range": {}}))
        self.ball_reset_position_x = self.ball_reset_position_y = None
        self.terminations = SimpleNamespace(time_out=1, goal_scored=1, goal_conceded=1, player_in_goal=1, opponent_in_goal=1)
        self.decimation, self.seed, self.episode_length_s = 4, 0, 1.0


GYM_ID = "FakeKlaskR2Ft5barDynbp-v0"
if GYM_ID not in gym.registry:
    gym.register(GYM_ID, entry_point=FakeSim, kwargs={"env_cfg_entry_point": FakeEnvCfg}, disable_env_checker=True,
                 order_enforce=False)


class Passthrough(gym.Wrapper):
    def __init__(self, env, *args, **kwargs):
        super().__init__(env)


@pytest.fixture
def make_env(monkeypatch):
    """train_dreamer._make_env, extracted from its source and run with the real hardware and actuator wrappers."""
    act = _actuator_module(monkeypatch)
    managers = ModuleType("isaaclab.managers")
    managers.SceneEntityCfg = lambda *a, **k: SimpleNamespace(args=a, kwargs=k)
    managers.TerminationTermCfg = lambda **k: SimpleNamespace(**k)
    monkeypatch.setitem(sys.modules, "isaaclab.managers", managers)
    training = _load(TASK / "wrappers/klask_rl_training_wrappers.py", "klask_training_wrappers_5bar")
    observation = _load(TASK / "wrappers/klask_rl_ovservation_wrappers.py", "klask_observation_wrappers_5bar")
    velocity = _load(TASK / "wrappers/velocity_scale_wrapper.py", "klask_velocity_scale_wrapper_5bar")
    pkg = "klask_rl.tasks.manager_based.klask_rl"
    monkeypatch.setitem(sys.modules, f"{pkg}.actuator_model.actuator_lag",
                        _load(TASK / "actuator_model/actuator_lag.py", "klask_actuator_lag_5bar"))
    utils = ModuleType(f"{pkg}.utils_manager_based")
    utils.ball_stalled = lambda *a, **k: None
    utils.reset_ball_outside_midline_band = lambda *a, **k: None  # reachable starts (ball_reset_min_abs_y)
    monkeypatch.setitem(sys.modules, f"{pkg}.utils_manager_based", utils)
    rewards = ModuleType(f"{pkg}.env_cfg.klask_rl_rewards_cfg")
    rewards._opponent_reward_terms = {}
    monkeypatch.setitem(sys.modules, f"{pkg}.env_cfg.klask_rl_rewards_cfg", rewards)
    opp_reward = ModuleType(f"{pkg}.wrappers.klask_rl_training_wrappers")
    opp_reward.OpponentRewardWrapper = Passthrough
    monkeypatch.setitem(sys.modules, f"{pkg}.wrappers.klask_rl_training_wrappers", opp_reward)

    source = (DREAMER / "train_dreamer.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_make_env")
    namespace = {
        "OmegaConf": OmegaConf, "RenderCfg": lambda **k: k, "apply_camera_size_to_env_cfg": lambda cfg, size: None,
        "configure_domain_randomization": lambda cfg, dr: None,
        "ActuatorModelWrapper": functools.partial(act.ActuatorModelWrapper, device="cpu"),
        "KlaskRlCollisionAvoidanceWrapper": training.KlaskRlCollisionAvoidanceWrapper,
        "OpponentActionWrapper": observation.OpponentActionWrapper, "VelocityScaleWrapper": velocity.VelocityScaleWrapper,
        "HardwareSchedule": HW.HardwareSchedule, "HardwareScheduleWrapper": HW.HardwareScheduleWrapper,
        "InitializationWrapper": training.InitializationWrapper, "CurriculumWrapper": Passthrough,
        "DreamerSelfPlayWrapper": Passthrough, "KlaskRlRandomOpponentWrapper": Passthrough,
        "EpisodeTagTracker": Passthrough, "EventFlagWrapper": Passthrough, "EpisodeMetricsWrapper": Passthrough,
        "RewardWeightLogWrapper": Passthrough, "_make_reward_term_bool_checker": lambda term: None,
        "IsaacLabVecEnv": lambda env, simulation_app=None: env, "simulation_app": None,
        "_self_play_wrapper": None, "_tag_tracker": None, "_hw_schedule_wrapper": None,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), "train_dreamer._make_env", "exec"), namespace)

    def build(cfg):
        env = namespace["_make_env"](
            cfg.env, GYM_ID, None, self_play=True, self_play_config={}, prioritized_cfg=cfg.buffer.prioritized,
            trajectory_mirroring=True,
        )
        return env, namespace["_hw_schedule_wrapper"], FakeSim.last_env

    return build


def _chain(env):
    out = []
    while isinstance(env, gym.Wrapper):
        out.append(env)
        env = env.env
    return out


def _find(env, name):
    return [w for w in _chain(env) if type(w).__name__ == name]


def _need_nets():
    if not (V1_NET.is_file() and FIVEBAR_NET.is_file()):
        pytest.skip("actuator networks not available (run in the container)")


def test_env_chain_blends_the_actuator_with_the_schedule(make_env):
    _need_nets()
    short_end = START + 16 * 50  # 50 vector steps of ramp (the launcher's override path, shortened)
    cfg = _compose(_launcher_overrides()[:-1] + [f"env.hardware_schedule.steps=[{START},{short_end}]"])
    env, hw, sim = make_env(cfg)
    names = [type(w).__name__ for w in _chain(env)]
    print("chain (outer -> inner):", " -> ".join(names))
    i = names.index
    assert i("HardwareScheduleWrapper") + 1 == i("VelocityScaleWrapper") < i("ActuatorModelWrapper") < i(
        "OpponentActionWrapper") < i("KlaskRlCollisionAvoidanceWrapper")
    assert "ActuatorLagWrapper" not in names
    act = _find(env, "ActuatorModelWrapper")[0]
    vs, ca = _find(env, "VelocityScaleWrapper")[0], _find(env, "KlaskRlCollisionAvoidanceWrapper")[0]
    assert act.model_from is not None and hw._actuator is act
    # The end network is env.actuator_model.checkpoint (5-bar), the start network actuator_from (v1).
    ref5 = torch.load(FIVEBAR_NET, map_location="cpu")
    ref1 = torch.load(V1_NET, map_location="cpu")
    assert all(torch.equal(act.model.state_dict()[k], ref5[k]) for k in ref5)
    assert all(torch.equal(act.model_from.state_dict()[k], ref1[k]) for k in ref1)

    hw.set_step(START)  # as train_dreamer after the checkpoint restore
    assert (vs.max_velocity, vs.max_acceleration, ca.MAX_VEL, act.blend_from_weight) == (0.4, 10.0, 0.4, 1.0)
    trainer = {"step": START - 16 * 10}
    hw.bind_step(lambda: trainer["step"])
    env.reset()
    for k in range(80):
        trainer["step"] += 16
        env.step(torch.ones(sim.num_envs, 4) * 0.5)
        p = hw.schedule.progress(trainer["step"])
        v, a = hw.schedule.values(trainer["step"])
        assert act.blend_from_weight == pytest.approx(1.0 - p)
        assert vs.max_velocity == pytest.approx(v) and vs.max_acceleration == pytest.approx(a) and ca.MAX_VEL == pytest.approx(v)
        assert hw.current["actuator_blend"] == pytest.approx(p)
        if k in (0, 9, 10, 35, 59, 60, 79):
            print(f"step {trainer['step']:>9,}: p {p:.3f} v_max {v:.3f} a_max {a:.2f} blend_from {act.blend_from_weight:.3f}"
                  f" | sim got {[round(x, 4) for x in sim.received[-1][0].tolist()]}")
    assert act.blend_from_weight == 0.0 and hw.current["max_velocity"] == 0.7  # pure 5-bar after the ramp


def test_restart_continues_the_blend_at_the_checkpoint_step(make_env):
    _need_nets()
    cfg = _compose(_launcher_overrides())
    env, hw, sim = make_env(cfg)
    act, vs = _find(env, "ActuatorModelWrapper")[0], _find(env, "VelocityScaleWrapper")[0]
    resumed = START + 100_000  # middle of the ramp
    hw.set_step(resumed)
    trainer = {"step": resumed}
    hw.bind_step(lambda: trainer["step"])
    assert act.blend_from_weight == pytest.approx(0.5) and vs.max_velocity == pytest.approx(0.55)
    env.reset()
    trainer["step"] += 16
    env.step(torch.ones(sim.num_envs, 4))
    assert act.blend_from_weight == pytest.approx(0.5 - 16 / 200_000)
    hw.set_step(0)  # the own counter is ignored once bound to the trainer
    assert hw.step_count == resumed + 16


def test_actuator_from_needs_the_actuator_model(make_env):
    cfg = _compose(_launcher_overrides() + ["env.actuator_model.enable=false"])
    with pytest.raises(ValueError, match="actuator_from needs env.actuator_model.enable"):
        make_env(cfg)


# =====================================================================================================================
# 4. The composed config versus exact_dynbp_s0's saved config
# =====================================================================================================================


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


INTENDED = {
    "wandb_name", "logdir", "finetune_from.checkpoint", "finetune_from.expect_step", "finetune_from.source", "env.steps",
    "env.max_velocity", "env.max_acceleration", "env.actuator_model.checkpoint", "env.actuator_lag.enable",
    "env.hardware_schedule.enable", "env.hardware_schedule.steps", "env.hardware_schedule.max_velocity",
    "env.hardware_schedule.max_acceleration", "env.hardware_schedule.actuator_from",
}
# Model options added after exact_dynbp_s0 ran (absent from its saved config), at their defaults: no behaviour change.
NEW_DEFAULTS = {"model.amp_dtype": "float16"}


def test_composed_config_differs_from_exact_dynbp_s0_only_in_the_intended_keys():
    saved_path = SOURCE_RUN / ".hydra/config.yaml"
    if not saved_path.is_file():
        pytest.skip("exact_dynbp_s0 saved config not available")
    saved = _flat(OmegaConf.to_container(OmegaConf.load(saved_path), resolve=False))
    new = _flat(OmegaConf.to_container(_compose(_launcher_overrides(gpu=0)), resolve=False))  # the source ran on GPU 0
    diff = {k for k in saved.keys() | new.keys() if saved.get(k, "<absent>") != new.get(k, "<absent>")}
    print(f"\n--- composed {CONFIG_NAME} (GPU 0) vs exact_dynbp_s0/.hydra/config.yaml: {len(diff)} keys differ")
    for k in sorted(diff):
        print(f"  {k}: {saved.get(k, '<absent>')!r} -> {new.get(k, '<absent>')!r}")
    unexpected = diff - INTENDED - set(NEW_DEFAULTS)
    assert not unexpected, unexpected
    for k, v in NEW_DEFAULTS.items():
        if k in diff:
            assert k not in saved and new[k] == v, (k, new.get(k))
    assert {"env.max_velocity", "env.hardware_schedule.actuator_from", "env.actuator_model.checkpoint"} <= diff
    # The training method is the source's: dynamics backprop with its mix and checkpointing, exact arm, same model.
    for k in ("model.actor_grad", "model.actor_grad_mix", "model.actor_grad_checkpoint", "model.compile_mode",
              "opponent_separation.enabled", "model.imag_opponent_recompute", "micro_batch_size", "batch_size"):
        assert new[k] == saved[k], k
    assert new["model.actor_grad"] == "dynamics" and new["env.steps"] == END


def test_config_defaults_equal_the_launcher_values():
    """Running the config without the launcher's overrides gives the same run (apart from devices/logdir paths)."""
    plain = _flat(OmegaConf.to_container(_compose([]), resolve=False))
    launched = _flat(OmegaConf.to_container(_compose(_launcher_overrides(gpu=0)), resolve=False))
    diff = {k for k in plain if plain[k] != launched.get(k)}
    assert diff <= {"wandb_name", "logdir", "device", "sim_device", "train_devices", "finetune_from.checkpoint"}, diff
    assert plain["finetune_from.checkpoint"] == "${logdir}/init/exact_dynbp_s0_2m.pt"


# =====================================================================================================================
# 5. The real source checkpoint
# =====================================================================================================================


def test_real_source_checkpoint_step_and_trainer_state():
    if not SOURCE_CKPT.is_file():
        pytest.skip("exact_dynbp_s0/checkpoint_2000000.pt not available")
    before = (SOURCE_CKPT.stat().st_size, SOURCE_CKPT.stat().st_mtime_ns)
    ck = torch.load(SOURCE_CKPT, map_location="cpu", mmap=True, weights_only=False)
    assert check_finetune_checkpoint(ck, START) == START == OmegaConf.load(CONFIG).finetune_from.expect_step
    assert checkpoint_step(SOURCE_CKPT) == START  # the launcher's check
    for key in ("scheduler_state_dict", "scaler_state_dict", "slow_value_updates", "optims_state_dict", "pfsp_state"):
        assert key in ck, key
    del ck
    assert (SOURCE_CKPT.stat().st_size, SOURCE_CKPT.stat().st_mtime_ns) == before


def test_real_source_checkpoint_loads_into_the_composed_agent():
    """The composed fine-tune model (dynamics backprop, the branch's r2dreamer) takes exact_dynbp_s0's weights with no
    missing and no unexpected keys (apart from the inference copies, which are synced from the trained modules)."""
    if not SOURCE_CKPT.is_file():
        pytest.skip("exact_dynbp_s0/checkpoint_2000000.pt not available")
    import copy

    import numpy as np

    if not (DREAMER / "r2dreamer/dreamer.py").is_file():
        pytest.skip("scripts/dreamer/r2dreamer missing (run from a container code copy)")
    sys.path.insert(0, str(DREAMER / "r2dreamer"))
    from dreamer import Dreamer

    cfg = _compose(_launcher_overrides())
    model = copy.deepcopy(cfg.model)
    from omegaconf import open_dict

    with open_dict(model):
        model.compile = False
        for k in ("device", "sim_device", "train_device"):
            model[k] = "cpu"
        model.train_devices = ["cpu"]
        model.micro_batch_size = int(cfg.micro_batch_size)  # as train_dreamer.main before Dreamer(...)
        model.prio_burn_in = int(cfg.buffer.prioritized.burn_in)
        model.opponent_separation = True
        model.imag_opponent = "selfplay"
        model.trajectory_mirroring = True
        model.aligned_opponent_action = True
    size = tuple(cfg.env.size)
    image = gym.spaces.Box(0, 255, (*size, 3), dtype=np.uint8)
    obs_space = gym.spaces.Dict({"image": image, "opponent_image": image})
    agent = Dreamer(model, obs_space, gym.spaces.Box(-1, 1, (2,), dtype=np.float32))
    assert agent.actor_grad == "dynamics"
    ck = torch.load(SOURCE_CKPT, map_location="cpu", mmap=True, weights_only=False)
    missing, unexpected = agent.load_state_dict(ck["agent_state_dict"], strict=False)
    missing = [k for k in missing if not k.startswith("_inference_")]
    # The imagination opponent's modules (_imag_opp_*) are registered by train_dreamer's self-play setup before the load;
    # this bare agent does not have them, so their saved weights come back as "unexpected" here (training restores them).
    unexpected = [k for k in unexpected if not k.startswith(("_inference_", "_imag_opp"))]
    print(f"agent: {sum(p.numel() for p in agent.parameters()):,} parameters; missing {missing[:5]}, unexpected {unexpected[:5]}")
    assert missing == [] and unexpected == [], (missing[:10], unexpected[:10])


# =====================================================================================================================
# 6. The launcher (DRY_RUN: copy logic + trainer command, no GPU)
# =====================================================================================================================


def _python():
    py = Path("/workspace/isaaclab/_isaac_sim/python.sh")
    return str(py) if py.is_file() else sys.executable


def _launch(tmp_path, src, **env):
    run_env = {**os.environ, "GPU": "3", "C": str(ROOT), "T": str(tmp_path / "runs"), "SRC": str(src), "DRY_RUN": "1",
               "PY": _python(), **{k: str(v) for k, v in env.items()}}
    return subprocess.run(["bash", str(LAUNCHER)], env=run_env, capture_output=True, text=True, timeout=600)


def test_launcher_copies_once_and_passes_the_schedule(tmp_path):
    src = tmp_path / "source_run/checkpoint_2000000.pt"
    src.parent.mkdir()
    torch.save({"step": START, "agent_state_dict": {}, "optims_state_dict": {}}, src)
    src_stat = (src.stat().st_size, src.stat().st_mtime_ns)
    out = _launch(tmp_path, src)
    assert out.returncode == 0, out.stderr
    d = tmp_path / "runs/ft_5bar_dynbp"
    init = d / "init/exact_dynbp_s0_2m.pt"
    assert init.read_bytes() == src.read_bytes() and (d / "init/COPY_DONE").is_file()
    assert (src.stat().st_size, src.stat().st_mtime_ns) == src_stat  # the source is only read
    cmd = out.stdout.split("\n")
    print("\n".join(cmd))
    for arg in (
        "--config-name=config-sprite-r2-pfsp-eff-v2-5bar-dynbp-ft", "wandb_name=r2_pfsp_v2_ft_5bar_dynbp", f"logdir={d}",
        "device=cuda:3", "train_devices=[cuda:3]", "micro_batch_size=10", f"env.steps={END}",
        "opponent_separation.enabled=true", "model.imag_opponent_recompute=true", "model.actor_grad=dynamics",
        f"finetune_from.checkpoint={init}", f"finetune_from.expect_step={START}",
        f"env.hardware_schedule.steps=[{START},{RAMP_END}]", "WANDB_MODE=online",
    ):
        assert arg in cmd, arg
    assert "start checkpoint copied (step 2000000, byte-identical to the source)" in (tmp_path / "runs/STATUS").read_text()
    mtime = init.stat().st_mtime_ns
    (d / "latest.pt").write_bytes(b"own")
    torch.save({"step": START + 1}, src)
    out2 = _launch(tmp_path, src)
    assert out2.returncode == 0 and out2.stdout == out.stdout and init.stat().st_mtime_ns == mtime


def test_launcher_refuses_a_source_at_another_step(tmp_path):
    src = tmp_path / "checkpoint.pt"
    torch.save({"step": START + 16}, src)
    out = _launch(tmp_path, src, NAME="wrong_step")
    assert out.returncode == 1
    assert "expected START=2000000; not started" in (tmp_path / "runs/STATUS").read_text()


def test_smoke_script_uses_this_launcher():
    smoke = (SCRIPTS / "experiments/run_scripts/r2_ft_5bar_dynbp_smoke.sh").read_text()
    assert "r2_ft_5bar_dynbp_run.sh" in smoke and "WANDB_MODE=disabled" in smoke and "RAMP=8000" in smoke


# =====================================================================================================================
# 7. The watch config (self-play games for watching at the end)
# =====================================================================================================================

WATCH = SCRIPTS / "tournament/configs/watch_ft_5bar_dynbp_selfplay.yaml"


def test_watch_config_plays_the_end_checkpoint_on_its_own_5bar_hardware():
    w = OmegaConf.to_container(OmegaConf.load(WATCH), resolve=True)
    assert w["episode_length_s"] == 30.0 and w["games"] == w["num_envs"] == 10  # one game per env, 30 s cap
    assert "D-RSSM" in w["agents"]  # run_tournament.py's environment-config provider
    a, b = w["agents"]["R2-5bar-dynbp-A"], w["agents"]["R2-5bar-dynbp-B"]
    assert a == b and a["checkpoint"].endswith(f"r2_pfsp_v2/ft_5bar_dynbp/checkpoint_{END}.pt")
    assert w["hardware"] == {"from_agent": "R2-5bar-dynbp-A"} and w["matches"][0]["record_states"] is True
    mh = _load(SCRIPTS / "tournament/match_hardware.py", "klask_match_hardware_5bar")
    block, _timing = mh.training_hardware(OmegaConf.to_container(_compose(_launcher_overrides()), resolve=True))
    mh.validate_block(block, "ft_5bar_dynbp")
    assert block["max_velocity"] == 0.7 and block["max_acceleration"] == 15.0
    assert block["actuator_model"]["enable"] is True and block["actuator_model"]["checkpoint"].endswith(FIVEBAR_NET.name)
    assert "hardware_schedule" not in block  # matches use the end hardware, never the training ramp
    launcher = (SCRIPTS / "experiments/run_scripts/watch_ft_5bar_dynbp.sh").read_text()
    assert "PYTHONPATH=$C/source/klask_rl" in launcher and "--project-root" not in launcher.split("set -u", 1)[1]
