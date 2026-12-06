import torch
from gymnasium import Wrapper


class CommandWallBrakeWrapper(Wrapper):
    """Brake the velocity COMMAND near the walls, the way the 5-bar rig does (sim-to-real report 2026-10-26, T1).

    KlaskRlCollisionAvoidanceWrapper caps the peg's realised velocity right before the physics, from the true
    position. The rig cannot do that: its commander brakes the command, and the arm follows ~36 ms later. Since
    the rig's fix R2 (2026-10-26) it brakes on the adapter's position target, which runs ~36 ms ahead of the arm.
    This wrapper does the same in the sim: per axis, the command toward a wall is capped at
    ``ramp_speed * d / ramp_distance``, where ``d`` is the distance from the position predicted ``lead_s`` ahead
    (``p + v * lead_s``) to the safe box edge (0 at or beyond the edge). The actuator model then acts after the
    brake, as on the rig, so the peg can overshoot a little near the walls, as the real arm does.

    Defaults are the rig's: safe box [0.01, 0.18] x [0.01, 0.31] in image coordinates (image x = sim y + 0.21 in a
    player's own frame, image y = sim x + 0.16), i.e. x in [-0.15, 0.15], y in [-0.20, -0.03] m; ramp 0.68 m/s at
    87.5 mm.

    Placement: between VelocityScaleWrapper (outer: [-1, 1] -> m/s and the rate cap) and the actuator model (inner).
    There both pegs' commands are in their own frames (OpponentActionWrapper sits further inside), as are the
    positions and velocities in obs["policy"] (peg 1) and obs["opponent"] (peg 2, rotated 180 degrees).

    ``pegs`` limits the brake to those pegs (0 = Peg_1, 1 = Peg_2; tournament per-seat hardware); the other pegs'
    commands pass through unchanged.

    ``pos_offset_mean`` / ``pos_offset_spread`` [m, own frame]: the rig brakes on the ENCODER (magnet) position, while
    the peg that hits the ball (the sim's peg, what the camera sees) does not sit rigidly on the magnet. Per game and
    peg, the brake's position is the peg's plus an offset drawn uniformly in mean +- spread per axis (rig session
    2026-10-27: in play the camera peg sat 5-8 mm toward the robot's own back wall of the encoder position, i.e. the
    magnet is ~+5 mm in own-frame y; +-4 mm between games). Off by default.

    ``after_brake_max_dv`` [m/s per step]: the rig's position adapter limits the change of the braked target velocity
    on the VECTOR, |v - v_prev| <= max_accel * dt (CartesianCommandAdapter.step, after the brake; rig session
    2026-10-28: 18.5 m/s^2 x 20 ms = 0.37 m/s in the s2r12 profile). Without it the brake can make the command jump more
    than the policy's own step cap (in the first LATENCY=low play game the adapter limit bound on 13% of ticks).
    ``v_prev`` is the previous limited command, 0 at a game's start. Off (None) by default. The adapter's vector
    speed cap (1.25 m/s) is not modelled: the policy's own cap is lower and the brake only shrinks a command.
    """

    def __init__(
        self,
        env,
        box_x=(-0.15, 0.15),
        box_y=(-0.20, -0.03),
        ramp_speed=0.68,
        ramp_distance=0.0875,
        lead_s=0.036,
        pos_idx=slice(0, 2),
        vel_idx=slice(2, 4),
        obs_pos_unit=(1.0, 1.0),
        obs_vel_unit=1.0,
        pegs=(0, 1),
        pos_offset_mean=(0.0, 0.0),
        pos_offset_spread=0.0,
        after_brake_max_dv=None,
        keepout_center=(0.0, -0.1765),
        keepout_radius=0.0,
        keepout_dt=0.02,
    ):
        super().__init__(env)
        if not (box_x[0] < box_x[1] and box_y[0] < box_y[1] and ramp_speed > 0 and ramp_distance > 0 and lead_s >= 0):
            raise ValueError(f"bad wall brake geometry: {box_x}, {box_y}, {ramp_speed}, {ramp_distance}, {lead_s}")
        device = env.unwrapped.device
        self._lo = torch.tensor([box_x[0], box_y[0]], dtype=torch.float32, device=device)
        self._hi = torch.tensor([box_x[1], box_y[1]], dtype=torch.float32, device=device)
        self._slope = float(ramp_speed) / float(ramp_distance)
        self._lead = float(lead_s)
        self._pos_idx, self._vel_idx = pos_idx, vel_idx
        self._pos_unit = torch.tensor([float(u) for u in obs_pos_unit], dtype=torch.float32, device=device)
        self._vel_unit = float(obs_vel_unit)
        self._pred = None  # (num_envs, 2 pegs, 2 axes): predicted own-frame positions
        self._pegs = torch.tensor([peg in tuple(pegs) for peg in (0, 1)], device=device)[None, :, None]
        self._offset_mean = torch.tensor([float(v) for v in pos_offset_mean], dtype=torch.float32, device=device)
        self._offset_spread = float(pos_offset_spread)
        self._offset = self._offset_mean.expand(int(env.unwrapped.num_envs), 2, 2).clone()  # env, peg, axis
        self._max_dv = None if after_brake_max_dv is None else float(after_brake_max_dv)
        self._v_prev = torch.zeros(int(env.unwrapped.num_envs), 2, 2, device=device)  # last applied command (m/s)
        # Own-goal keep-out (2026-11-03, rig adapter own_goal_keepout; off when keepout_radius == 0): see keepout().
        self._ko_c = torch.tensor([float(v) for v in keepout_center], dtype=torch.float32, device=device)
        self._ko_r = float(keepout_radius)
        self._ko_dt = float(keepout_dt)
        print(
            f"CommandWallBrakeWrapper: box x {tuple(box_x)}, y {tuple(box_y)} m (own frame), "
            f"ramp {ramp_speed} m/s at {ramp_distance} m, brake on the position {1000 * lead_s:.0f} ms ahead, "
            f"pegs {tuple(pegs)}, brake position = peg + {tuple(pos_offset_mean)} +- {pos_offset_spread} m per game, "
            f"after-brake |dv| <= {self._max_dv} m/s per step, own-goal keep-out r {self._ko_r} m at "
            f"{tuple(keepout_center)} (own frame, dt {self._ko_dt} s)"
        )

    def _draw_offset(self, ids):
        if self._offset_spread > 0:
            noise = (2.0 * torch.rand(int(ids.numel()), 2, 2, device=self._offset.device) - 1.0) * self._offset_spread
            self._offset[ids] = self._offset_mean + noise

    def _predict(self, obs):
        pegs = []
        for key in ("policy", "opponent"):
            p = obs[key][:, self._pos_idx] * self._pos_unit
            v = obs[key][:, self._vel_idx] * self._vel_unit
            pegs.append(p + v * self._lead)
        self._pred = torch.stack(pegs, dim=1) + self._offset

    def brake(self, commands):
        """Commands (num_envs, 4) in m/s, own frames -> braked commands (new tensor)."""
        cmd = commands.reshape(-1, 2, 2)
        cap_hi = self._slope * (self._hi - self._pred).clamp(min=0.0)
        cap_lo = self._slope * (self._pred - self._lo).clamp(min=0.0)
        braked = torch.maximum(torch.minimum(cmd, cap_hi), -cap_lo)
        if self._max_dv is not None:
            dv = braked - self._v_prev
            scale = (self._max_dv / dv.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1.0)
            braked = self._v_prev + dv * scale
        if self._ko_r > 0:
            braked = self.keepout(braked)
        return torch.where(self._pegs, braked, cmd).reshape(commands.shape)

    def keepout(self, cmd):
        """Own-goal keep-out on the (env, peg, axis) m/s commands, own frames, after the wall brake and the
        after-brake |dv| limit, as the rig's CartesianCommandAdapter._slide (rig-test cartesian_command_adapter.py
        :101-121, 160-164; centre (0.0335, 0.160) m in the commander board frame = (0.0, -0.1765) m in the sim's own
        frame, radius 35 mm on the magnet centre). The anchor is the brake's position estimate (``self._pred``: peg +
        offset, ``lead_s`` ahead, i.e. where the rig's target runs). The candidate target anchor + v * dt is projected
        radially onto the circle of radius r_eff = min(r, |anchor - c|) when it lies inside it: the tangential part
        survives, a peg already inside cannot go deeper and is not pushed out. The command becomes (target - anchor) / dt."""
        anchor = self._pred
        c = self._ko_c
        cand = anchor + cmd * self._ko_dt
        r_eff = torch.minimum(torch.full_like(anchor[..., :1], self._ko_r), (anchor - c).norm(dim=-1, keepdim=True))
        rel = cand - c
        dist = rel.norm(dim=-1, keepdim=True)
        inside = dist < r_eff
        # direction for the projection; at the exact centre use the anchor's direction
        a_rel = anchor - c
        direction = torch.where(dist > 1e-9, rel / dist.clamp(min=1e-9), a_rel / a_rel.norm(dim=-1, keepdim=True).clamp(min=1e-9))
        projected = c + direction * r_eff
        target = torch.where(inside, projected, cand)
        return (target - anchor) / self._ko_dt

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._draw_offset(torch.arange(self._offset.shape[0], device=self._offset.device))
        self._v_prev.zero_()
        self._predict(obs)
        return obs, info

    def step(self, actions, *args, **kwargs):
        applied = self.brake(actions)
        obs, rew, terminated, truncated, info = self.env.step(applied, *args, **kwargs)
        self._v_prev = applied.reshape(-1, 2, 2).clone()
        done = (terminated | truncated).nonzero(as_tuple=True)[0]
        if done.numel():
            self._draw_offset(done)
            self._v_prev[done] = 0.0
        self._predict(obs)
        return obs, rew, terminated, truncated, info
