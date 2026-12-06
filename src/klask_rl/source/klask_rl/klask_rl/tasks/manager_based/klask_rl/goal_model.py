"""Fitted goal-hole model (env.goal_model; built 2026-11-16; OFF unless the Hydra env block enables it).

User 2026-11-16: "its not only about speed but centering like angle and so ... its not properly modeled in sim when
its actually a goal. we need to properly model it."

The sim board is flat and the holes are only drawn. The stock rule (utils_manager_based.ball_in_goal) counts a goal
when the ball centre is inside a 19.05 mm circle at the 20 ms env-step check (and slower than 5 m/s). On the rig only
40% of such passes are goals (true_goals_20261115), and fast balls can cross the circle between two checks.

This module replaces that rule by a model fitted to 339 min of rig video (logs/experiments/goal_model_20261116,
code/goal_physics.py is the same model as an offline emulator). It runs at EVERY physics step (1 ms) on the ball's own
path, so no ball can skip a hole:
  1. DISH: within R_out of a hole centre (outside R) the board slopes toward the hole: the ball gets an acceleration
     a_f toward the centre (applied as a force on the centre plus the matching torque, so a rolling ball keeps
     rolling). Slow balls passing near the edge curve in; fast ones barely bend.
  2. DROP: while the ball centre is within R it is unsupported; it falls in once the time it has spent over the hole
     in this pass reaches a drop time t_c, drawn per pass from LogNormal(ln t_c0, sigma); on a share p_skip of the
     passes it cannot drop at all (fitted: a ball hopping or skidding over the hole). A ball that stops over the hole
     therefore always drops in the end. With beta != 0 the median drop time scales with the speed at which the ball
     entered the circle, t_c0 (v_entry / 1 m/s)^beta (a fast ball skids or hops and takes longer to sink).
  3. HOP: a ball that leaves the circle without dropping hits the far rim. If the exit point is on the end-wall side
     (normal's component toward the end wall > nu_min), it hops off the rim and falls back in with probability
     p_max * sigmoid((v_n - v_h) / s_h), v_n its speed into the rim (fast balls).
  4. RIM: otherwise the ball leaves with v' = k_n max(v_n, 0) n + sign(v_t) max(k_t |v_t|, v_t_min) t (normal n,
     tangent t at the exit point; measured on the rig: the far rim takes almost all the speed into it and keeps most
     of the speed along it; a ball cannot rest on the rim, it rolls off sideways at >= v_t_min, to a random side when
     it met the rim dead centre), applied as a one-step impulse (force m dv / dt and the matching torque).
Pass bookkeeping (as goal_physics.py): a pass starts when the centre comes within R and ends only once it is h_exit
beyond R (time over the hole counts only within R); the rim acts only on a real hit (speed into the rim > v_rim_min,
else the ball rolls off unchanged); after a rim hit the dish is off for that ball until it has left R_out. (Without
this a slow ball chattered around the rim edge: 65 one-millisecond passes per table-minute in self-play.)
A captured ball is latched per env and hole until the env resets; ``ball_captured_in_goal`` (same signature as
ball_in_goal) reads it, so every termination and reward term that names a hole sees the fitted rule.

``mode``: "rule" (the fitted rule decides; physics with dish and rim) or "shadow" (the stock rule decides; this
module only tracks what the fitted rule would say on the unmodified path, no forces).

Hook: the ball's write_data_to_sim (called once per physics step, before PhysX steps). With ball_physics' BallDrag
(installed at the env's first reset, after this module) the order each step is BallDrag (sets the ball's wrench) ->
this module (adds its force) -> Isaac Lab's write. The state read in a step is the state after the previous step.
"""

from __future__ import annotations

import math

import torch

BALL_RADIUS = 0.007
PARAM_KEYS = ("R", "R_out", "a_f", "t_c0", "sigma", "beta", "p_skip", "p_max", "v_h", "s_h", "nu_min", "k_n", "k_t",
              "v_t_min", "h_exit", "v_rim_min")
# Fitted 2026-11-16 (README goal_model); the yaml block normally gives them explicitly.
DEFAULTS = dict(mode="rule", dish=True, rim=True, hop=True, R=0.017, R_out=0.022, a_f=0.5, t_c0=0.030, sigma=0.4, beta=0.0, p_skip=0.0,
                p_max=0.5, v_h=1.7, s_h=0.1, nu_min=0.5, k_n=0.0, k_t=0.8, v_t_min=0.2, h_exit=0.0015,
                v_rim_min=0.05, log=False)


def goal_model_block(env_config) -> dict | None:
    """The env.goal_model block as a plain dict when enabled, else None (block absent or enable false)."""
    raw = getattr(env_config, "goal_model", None)
    if raw is None:
        return None
    try:
        from omegaconf import OmegaConf

        d = OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else dict(raw)
    except ImportError:  # pragma: no cover
        d = dict(raw)
    if not bool(d.get("enable", False)):
        return None
    out = dict(DEFAULTS)
    out.update({k: v for k, v in d.items() if k != "enable"})
    if out["mode"] not in ("rule", "shadow"):
        raise ValueError(f"env.goal_model.mode must be 'rule' or 'shadow', got {out['mode']!r}")
    return out


def apply_goal_model_cfg(env_cfg, env_config) -> dict | None:
    """Before gym.make: in mode "rule", every termination / reward / opponent-reward term whose func is ball_in_goal
    gets ball_captured_in_goal (same params). Returns the block for install_goal_model (None when off)."""
    cfg = goal_model_block(env_config)
    if cfg is None:
        return None
    from klask_rl.tasks.manager_based.klask_rl.env_cfg.klask_rl_rewards_cfg import _opponent_reward_terms
    from klask_rl.tasks.manager_based.klask_rl.utils_manager_based import ball_in_goal

    swapped = []
    if cfg["mode"] == "rule":
        groups = [("terminations", env_cfg.terminations), ("rewards", getattr(env_cfg, "rewards", None)),
                  ("opponent_rewards", _opponent_reward_terms)]
        for gname, group in groups:
            if group is None:
                continue
            items = group.items() if isinstance(group, dict) else vars(group).items()
            for name, term in items:
                if getattr(term, "func", None) is ball_in_goal:
                    term.func = ball_captured_in_goal
                    swapped.append(f"{gname}.{name}")
                elif isinstance(getattr(term, "params", None), dict) and term.params.get("_goal_func") is ball_in_goal:
                    # 2026-11-18: a goal term already wrapped by another rule (biscuits.goal_with_biscuit_priority keeps
                    # the goal function in params["_goal_func"]), so the order of the two hooks does not matter
                    term.params["_goal_func"] = ball_captured_in_goal
                    swapped.append(f"{gname}.{name} (wrapped)")
        if not any(s.startswith("terminations.") for s in swapped):
            raise ValueError("env.goal_model: no termination term uses ball_in_goal; nothing to replace")
    print(f"Goal model ({cfg['mode']}): " + ", ".join(f"{k} {cfg[k]}" for k in PARAM_KEYS)
          + f"; dish {cfg['dish']}, hop {cfg['hop']}, rim {cfg['rim']}; terms using it: {', '.join(swapped) or 'none (shadow)'}")
    return cfg


def _holes_from_terms(env) -> list[tuple[float, float]]:
    tm = env.termination_manager
    holes = []
    for name in ("goal_conceded", "goal_scored"):
        if name in tm.active_terms:
            g = tm.get_term_cfg(name).params["goal"]
            holes.append((float(g[0]), float(g[1])))
    if len(holes) != 2:
        raise ValueError(f"env.goal_model: expected goal_conceded and goal_scored terminations, got {tm.active_terms}")
    return holes


def install_goal_model(env, cfg: dict) -> "GoalModel":
    """After gym.make (before the first reset): env.goal_model = GoalModel(...)."""
    env.goal_model = GoalModel(env, _holes_from_terms(env), cfg)
    return env.goal_model


def ball_captured_in_goal(env, asset_cfg, goal, max_ball_vel: float = 5.0, weight: float | None = None) -> torch.Tensor:
    """Drop-in for ball_in_goal: True where the fitted rule has the ball in this hole (latched until reset)."""
    gm = getattr(env, "goal_model", None)
    if gm is None:
        raise RuntimeError("ball_captured_in_goal needs env.goal_model (install_goal_model after gym.make)")
    out = gm.captured[:, gm.hole_index(goal)]
    return out if weight is None else weight * out


class GoalModel:
    def __init__(self, env, holes, cfg: dict):
        self.env = env
        self.ball = env.scene["ball"]
        self.cfg = dict(cfg)
        n, dev = env.num_envs, env.device
        self.n, self.dev = n, dev
        self.holes = [tuple(h) for h in holes]
        H = len(holes)
        self.c = torch.tensor(holes, dtype=torch.float32, device=dev)  # (H, 2) env frame
        self.udir = torch.tensor([[0.0, math.copysign(1.0, cy)] for _, cy in holes], dtype=torch.float32, device=dev)
        for k in PARAM_KEYS:
            setattr(self, k, float(cfg[k]))
        self.R_out = max(self.R_out, self.R)
        self.rule = cfg["mode"] == "rule"
        self.dish = bool(cfg["dish"]) and self.rule and self.a_f > 0
        self.rim = bool(cfg["rim"]) and self.rule
        self.hop = bool(cfg["hop"])
        self.dt = float(env.physics_dt)
        z = lambda dtype=torch.float32: torch.zeros(n, H, dtype=dtype, device=dev)  # noqa: E731
        self.inside = z(torch.bool)
        self.dish_off = z(torch.bool)
        self.t_acc = z()
        self.t_c = torch.full((n, H), self.t_c0, device=dev)
        self.u_hop = z()
        self.captured = z(torch.bool)
        self.route = z(torch.int8)  # 1 drop, 2 hop
        # counters since install (for tests and logging): passes entered, exits without capture (rim), drops, hops
        self.n_pass = z(torch.int32)
        self.n_rim = z(torch.int32)
        self.n_drop = z(torch.int32)
        self.n_hop = z(torch.int32)
        self.last_t_acc = z()  # t_acc of the last finished or captured pass
        self.last_vn = z()
        self._force = torch.zeros(n, 1, 3, device=dev)
        self._torque = torch.zeros(n, 1, 3, device=dev)
        self.refresh_mass()
        # hook: below an existing BallDrag, else on the ball (a BallDrag installed later wraps this one)
        drag = getattr(env, "ball_drag", None)
        if drag is not None:
            self._next_write = drag._orig_write
            drag._orig_write = self._write
        else:
            self._next_write = self.ball.write_data_to_sim
            self.ball.write_data_to_sim = self._write
        self._orig_reset_idx = env._reset_idx
        env._reset_idx = self._reset_idx
        print(f"GoalModel installed: holes {self.holes} (u toward the end walls {self.udir.tolist()}), mode "
              f"{cfg['mode']}, dish {self.dish}, rim {self.rim}, hop {self.hop}")

    def refresh_mass(self):
        self.mass = self.ball.root_physx_view.get_masses().reshape(-1).to(self.dev).float()

    def hole_index(self, goal) -> int:
        cy = float(goal[1])
        for i, (_, hy) in enumerate(self.holes):
            if abs(hy - cy) < 1e-6:
                return i
        raise KeyError(f"goal {goal} is not one of the model's holes {self.holes}")

    def _reset_idx(self, env_ids):
        self._orig_reset_idx(env_ids)
        ids = env_ids
        self.inside[ids] = False
        self.dish_off[ids] = False
        self.t_acc[ids] = 0.0
        self.captured[ids] = False
        self.route[ids] = 0
        self.refresh_mass()

    def _step(self):
        """One physics step: update the per-hole pass state; return this step's ball acceleration (N, 2) from the
        dish and the rim impulse (zeros in shadow mode)."""
        b = self.ball
        pos = b.data.root_pos_w[:, 0:2] - self.env.scene.env_origins[:, 0:2]
        vel = b.data.root_lin_vel_w[:, 0:2]
        rel = pos[:, None, :] - self.c[None]  # (N, H, 2)
        d = rel.norm(dim=-1).clamp(min=1e-9)
        nrm = rel / d[..., None]
        over = d < self.R
        now_in = over | (self.inside & (d < self.R + self.h_exit))
        self.dish_off = self.dish_off & (d < self.R_out)
        free = ~self.captured
        entry = over & ~self.inside & free
        # per-pass draws
        z = self.sigma * torch.randn_like(self.t_c)
        if self.beta != 0.0:
            z = z + self.beta * torch.log(vel.norm(dim=-1).clamp(min=0.05))[:, None]
        tc_new = self.t_c0 * torch.exp(z)
        if self.p_skip > 0:
            tc_new = torch.where(torch.rand_like(tc_new) < self.p_skip, torch.full_like(tc_new, float("inf")), tc_new)
        self.t_c = torch.where(entry, tc_new, self.t_c)
        self.u_hop = torch.where(entry, torch.rand_like(self.u_hop), self.u_hop)
        self.n_pass += entry.int()
        self.t_acc = self.t_acc + (over & free).float() * self.dt
        drop = over & free & (self.t_acc >= self.t_c)
        # exits without capture
        ex = self.inside & ~now_in & free
        vn = (vel[:, None, :] * nrm).sum(-1)
        tang = torch.stack((nrm[..., 1], -nrm[..., 0]), dim=-1)
        vt = (vel[:, None, :] * tang).sum(-1)
        hop = torch.zeros_like(ex)
        if self.hop and self.p_max > 0:
            nu = (nrm * self.udir[None]).sum(-1)
            p_hop = self.p_max * torch.sigmoid((vn.clamp(min=0.0) - self.v_h) / self.s_h)
            hop = ex & (nu > self.nu_min) & (self.u_hop < p_hop)
        cap = drop | hop
        self.route = torch.where(drop, torch.ones_like(self.route), self.route)
        self.route = torch.where(hop, torch.full_like(self.route, 2), self.route)
        self.n_drop += drop.int()
        self.n_hop += hop.int()
        rim = ex & ~hop & (vn > self.v_rim_min)
        self.n_rim += rim.int()
        self.dish_off = self.dish_off | rim
        self.last_t_acc = torch.where(ex | drop, self.t_acc, self.last_t_acc)
        self.last_vn = torch.where(ex, vn, self.last_vn)
        self.captured = self.captured | cap
        self.t_acc = torch.where(ex, torch.zeros_like(self.t_acc), self.t_acc)
        self.inside = now_in
        acc = torch.zeros_like(vel)
        if self.dish:
            ring = (d >= self.R) & (d < self.R_out) & free & ~self.dish_off
            acc = acc - (self.a_f * ring.float())[..., None].mul(nrm).sum(1)
        if self.rim:
            dvn = self.k_n * vn.clamp(min=0.0) - vn
            coin = torch.where(torch.rand_like(vt) < 0.5, -1.0, 1.0)
            sgn = torch.where(vt.abs() < 0.005, coin, torch.sign(vt))
            dvt = sgn * torch.clamp(self.k_t * vt.abs(), min=self.v_t_min) - vt
            dv = (rim.float() * dvn)[..., None] * nrm + (rim.float() * dvt)[..., None] * tang
            acc = acc + dv.sum(1) / self.dt
        return acc

    def _write(self):
        acc = self._step()
        if self.rule and (self.dish or self.rim):
            ma = self.mass[:, None] * acc
            self._force[:, 0, 0:2] = ma
            tq = 0.4 * BALL_RADIUS
            self._torque[:, 0, 0] = -tq * ma[:, 1]
            self._torque[:, 0, 1] = tq * ma[:, 0]
            b = self.ball
            if getattr(self.env, "ball_drag", None) is not None or getattr(self.env, "biscuit_sim", None) is not None:
                # BallDrag (or, without it, the biscuit sim, 2026-11-18) has just set this step's wrench; add ours
                b._external_force_b += self._force
                b._external_torque_b += self._torque
            else:
                b._external_force_b[:] = self._force
                b._external_torque_b[:] = self._torque
            b._use_global_wrench_frame = True
            b.has_external_wrench = True
        self._next_write()
