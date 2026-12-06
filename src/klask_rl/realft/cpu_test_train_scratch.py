"""realft CPU test (2026-11-01): the real trainer (train_dreamer.main) on the CPU with a tiny batch, realft on.

Proves the data path: real episodes load, every batch mixes sim and real rows, shapes match, losses are finite, the
realft/* world-model diagnostics are logged at the start and at the final checkpoint (before / after a few updates).
Test-only shims (the GPU trainer needs neither): the actuator network on the CPU (as smoke_train_env.py does) and the
GPU env stepper's CUDA assertion lifted; bfloat16 metrics cast to float32 for logging (numpy has no bfloat16).

    cd /opt/klask_realft && CUDA_VISIBLE_DEVICES= PYTHONPATH=source/klask_rl WANDB_MODE=disabled taskset -c 78-95 \
      /workspace/isaaclab/_isaac_sim/python.sh realft/cpu_test_train.py <logdir> [hydra overrides ...]
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGDIR = sys.argv[1]
OVERRIDES = sys.argv[2:]
sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "env.task=isaaclab_Klask-Rl-Dreamer-Sprite-v0"]
sys.path.insert(0, str(ROOT / "scripts" / "dreamer"))
import train_dreamer as td  # noqa: E402  (starts the simulator on the CPU)


class _CpuActuatorModelWrapper(td.ActuatorModelWrapper):
    def __init__(self, *a, **k):
        k.setdefault("device", "cpu")
        super().__init__(*a, **k)


td.ActuatorModelWrapper = _CpuActuatorModelWrapper
import env_stepper  # noqa: E402


def _step_any_device(self, action, done):
    trans, done = self._env.step(action, done)
    if trans.device != self._agent_device:
        trans = trans.to(self._agent_device)
        done = done.to(self._agent_device)
    return trans, done


env_stepper.GpuEnvStepper.step = _step_any_device
import tools  # noqa: E402

_to_np = tools.to_np


def _to_np_any(x):  # the CPU test runs bfloat16 (see cpu_test.sh); numpy has no bfloat16 for the metric logging
    import torch
    if isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
        x = x.float()
    return _to_np(x)


tools.to_np = _to_np_any


def main():
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "6")))
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "scripts" / "dreamer"), version_base=None):
        cfg = compose(config_name="config-sprite-r2-realft-scratch", overrides=[f"logdir={LOGDIR}"] + OVERRIDES)
    td.main(cfg)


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
