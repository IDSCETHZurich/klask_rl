"""Table tilt (env.table_tilt; built 2026-11-18 for the new recipe; OFF unless enabled).

User 2026-11-18: "randomize a bit the angle of the table, pitch and roll +-2 deg maybe, also default for future runs".

PhysX gravity is one vector for the whole scene, so the tilt is applied per env as the in-plane component of gravity,
a = g (sin roll, sin pitch) in the env frame (x across the board, y along it), drawn per episode:
roll, pitch ~ mean_deg + U(-max_deg, +max_deg) per axis, independently.
  - Ball: the force m a on the ball's centre, added to the ball model's own force every physics step (sim_fidelity.BallDrag
    and LearnedBallDrag read env.table_tilt_acc). No torque: gravity acts on the centre, and the board's friction makes
    the ball roll, so a rolling ball gains (5/7) |a| downhill, minus the rolling resistance; a ball at rest stays at rest
    while (5/7) |a| is below the rolling resistance (BallDrag removes up to all of the speed each step).
  - Free biscuits: the same in-plane acceleration a (they slide, no 5/7) enters their force balance (biscuits.py); with
    the static friction (mu_s g ~1.2 m/s^2) a resting biscuit stays at rest below ~7 deg.
  - Pegs: not changed. They are driven by velocity commands through the actuator model fitted on the real arm, which
    holds them against its own small gravity component; the sim's slider joints carry no in-plane gravity either.
Needs env.ball_physics with a ball model that installs BallDrag (slide_roll, or drag_curve with a decel table).

Off (block absent or enable false): nothing here runs; nothing reads it.
"""

from __future__ import annotations

import math

import torch

G = 9.81


def table_tilt_block(env_config) -> dict | None:
    raw = env_config.get("table_tilt", None) if hasattr(env_config, "get") else getattr(env_config, "table_tilt", None)
    if raw is None:
        return None
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(raw):
            raw = OmegaConf.to_container(raw, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    raw = dict(raw)
    if not bool(raw.get("enable", False)):
        return None
    if raw.get("max_deg") is None:
        raise ValueError("env.table_tilt.enable needs env.table_tilt.max_deg (the range is to be confirmed)")
    mean = [float(v) for v in (raw.get("mean_deg") or (0.0, 0.0))]
    if len(mean) != 2:
        raise ValueError("env.table_tilt.mean_deg must be [roll (x), pitch (y)] in degrees")
    out = {"max_deg": float(raw["max_deg"]), "mean_deg": mean}
    if not 0.0 <= out["max_deg"] <= 10.0 or max(abs(m) for m in mean) > 10.0:
        raise ValueError(f"env.table_tilt: angles must be within 10 deg, got {out}")
    return out


def reset_table_tilt(env, env_ids, max_deg: float, mean_deg=(0.0, 0.0)):
    """Reset event: a new tilt per env (degrees: [roll about the long axis -> x, pitch -> y])."""
    n_all, dev = env.num_envs, env.device
    if getattr(env, "table_tilt_acc", None) is None:
        env.table_tilt_acc = torch.zeros(n_all, 2, device=dev)
        env.table_tilt_deg = torch.zeros(n_all, 2, device=dev)
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    if ids.numel() == 0:
        return
    u = 2.0 * torch.rand(ids.numel(), 2, device=dev) - 1.0
    deg = torch.tensor([float(m) for m in mean_deg], device=dev)[None] + float(max_deg) * u
    env.table_tilt_deg[ids] = deg
    env.table_tilt_acc[ids] = G * torch.sin(torch.deg2rad(deg))


def apply_table_tilt_cfg(env_cfg, env_config) -> dict | None:
    """Before gym.make: the per-episode tilt draw as a reset event. Returns the block (None when off)."""
    cfg = table_tilt_block(env_config)
    if cfg is None:
        return None
    bp = env_config.get("ball_physics", None) if hasattr(env_config, "get") else getattr(env_config, "ball_physics", None)
    model = str(bp.get("ball_model", "drag_curve")) if bp is not None else ""
    if bp is None or not bool(bp.get("enable", False)) or (model == "drag_curve" and bp.get("decel") is None) or \
            (model == "slide_roll" and bp.get("rolling_decel") is None):
        raise ValueError("env.table_tilt needs env.ball_physics on with a ball model that installs BallDrag "
                         "(slide_roll, or drag_curve with a decel table): the tilt force rides on its hook")
    from isaaclab.managers import EventTermCfg as EventTerm

    env_cfg.events.table_tilt = EventTerm(func=reset_table_tilt, mode="reset",
                                          params={"max_deg": cfg["max_deg"], "mean_deg": tuple(cfg["mean_deg"])})
    mx, (r0, p0) = cfg["max_deg"], cfg["mean_deg"]
    print(f"Table tilt (env.table_tilt): roll {r0:+.2f} +- {mx:.2f} deg, pitch {p0:+.2f} +- {mx:.2f} deg per episode; "
          f"in-plane g up to {G * math.sin(math.radians(abs(r0) + mx)):.3f} / {G * math.sin(math.radians(abs(p0) + mx)):.3f} "
          f"m/s^2 on the ball (rolling: x 5/7) and free biscuits; pegs unchanged", flush=True)
    return cfg
