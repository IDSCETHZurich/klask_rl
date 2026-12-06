"""Magnet-peg backlash (env.magnet_backlash; s2r12b, rig backlash test 2026-10-30).

On the rig the arm moves a magnet under the board and the peg on top follows it with play: slow +-1-10 mm triangle
waves lose ~6-7 mm of magnet travel before the peg moves, and in sweeps at 0.02-0.5 m/s (10 m/s^2 reversals) the peg
trails the magnet by a constant 3.0-3.4 mm (x) / 3.9-4.0 mm (y) with no speed term: pure backlash, no inertial lag
(x and y are the same physically; the camera explains the difference).

Model: a symmetric RADIAL dead zone of radius d between a virtual magnet and the simulated peg, per peg:
  - the magnet is what the actuator network drives: its position is the integral of the commands this wrapper receives
    (the network's realised velocity; the encoder's view);
  - the peg (the body that touches the ball and is rendered) stays where it is while |magnet - peg| <= d, else it is
    dragged so that it ends the step exactly d behind the magnet: its joint velocity target for the step is
    (target - peg) / step_dt, and PhysX moves it (contacts with the ball, walls and limits act as before);
  - d is drawn per game and peg, uniform in d_range (default 2.5-4.5 mm around the measured 3.5 mm);
  - at every reset the magnet is put under the peg (both kept by a serve reset, both re-placed by a kick-off).
The own peg's state in the "policy" / "opponent" observations (columns 0:4, x, y, vx, vy in each seat's frame) is replaced
by the magnet's (position, velocity), as the rig reads its own arm from the encoders: everything above this wrapper that
reads that state (the actuator network's state input, the command-side wall brake) sees the magnet. Images, rewards
and terminations use the simulated peg. Innermost wrapper (world frame, directly on the Isaac Lab env).
"""

from __future__ import annotations

import gymnasium as gym
import torch

_JOINTS = ("slider_to_peg_1", "ground_to_slider_1", "slider_to_peg_2", "ground_to_slider_2")


class MagnetBacklashWrapper(gym.Wrapper):
    def __init__(self, env, d_range=(0.0025, 0.0045), obs_pos_unit=(1.0, 1.0), obs_vel_unit=1.0):
        super().__init__(env)
        u = env.unwrapped
        self.num_envs = int(u.num_envs)
        self.device = u.device
        self.dt = float(u.step_dt)
        self.d_range = (float(d_range[0]), float(d_range[1]))
        if not 0.0 <= self.d_range[0] <= self.d_range[1]:
            raise ValueError(f"env.magnet_backlash.d_range must be 0 <= lo <= hi, got {d_range}")
        self._klask = u.scene["klask"]
        self._jids = [self._klask.find_joints([j])[0][0] for j in _JOINTS]
        lim = self._klask.data.soft_joint_pos_limits[:, self._jids, :]  # (N, 4, 2)
        self._lo, self._hi = lim[..., 0].clone(), lim[..., 1].clone()
        self._pos_unit = torch.tensor([float(obs_pos_unit[0]), float(obs_pos_unit[1])], device=self.device)
        self._vel_unit = float(obs_vel_unit)
        n = self.num_envs
        self.magnet = torch.zeros(n, 4, device=self.device)  # peg 1 x, y, peg 2 x, y (board frame)
        self.magnet_vel = torch.zeros(n, 4, device=self.device)
        self.d = torch.zeros(n, 2, device=self.device)
        print(f"Magnet backlash: radial dead zone d ~ U{tuple(round(v * 1000, 2) for v in self.d_range)} mm per game and "
              "peg; the own-peg state in the observations is the magnet's", flush=True)

    # -- helpers --
    def peg_positions(self) -> torch.Tensor:
        return self._klask.data.joint_pos[:, self._jids]

    def _reset_ids(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self.magnet[ids] = self.peg_positions()[ids]
        self.magnet_vel[ids] = 0.0
        lo, hi = self.d_range
        self.d[ids] = lo + (hi - lo) * torch.rand(len(ids), 2, device=self.device)

    def _patch(self, obs):
        if not isinstance(obs, dict):
            return obs
        m, v = self.magnet, self.magnet_vel
        if "policy" in obs:
            p = obs["policy"].clone()
            p[:, 0:2] = m[:, 0:2] / self._pos_unit
            p[:, 2:4] = v[:, 0:2] / self._vel_unit
            obs["policy"] = p
        if "opponent" in obs:  # the opponent's own frame: the board turned by 180 degrees
            p = obs["opponent"].clone()
            p[:, 0:2] = -m[:, 2:4] / self._pos_unit
            p[:, 2:4] = -v[:, 2:4] / self._vel_unit
            obs["opponent"] = p
        return obs

    # -- gym API --
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_ids(torch.arange(self.num_envs, device=self.device))
        return self._patch(obs), info

    def step(self, action):
        vm = action[:, 0:4].to(self.device).float()
        m_next = self.magnet + vm * self.dt
        # the magnet's workspace: the peg's joint range, plus the play
        dd = self.d.repeat_interleave(2, dim=1)
        m_next = torch.max(torch.min(m_next, self._hi + dd), self._lo - dd)
        peg = self.peg_positions()
        target = peg.clone()
        for k in range(2):
            sl = slice(2 * k, 2 * k + 2)
            delta = m_next[:, sl] - peg[:, sl]
            dist = delta.norm(dim=-1)
            excess = (dist - self.d[:, k]).clamp(min=0.0)
            target[:, sl] = peg[:, sl] + delta * (excess / dist.clamp(min=1e-9))[:, None]
        peg_cmd = action.clone()
        peg_cmd[:, 0:4] = (target - peg) / self.dt
        obs, rew, terminated, truncated, info = self.env.step(peg_cmd)
        # games that ended were reset inside env.step: magnet under the (new) peg, at rest, a new d (no GPU sync)
        done = (terminated | truncated).reshape(-1, 1).bool().to(self.device)
        lo, hi = self.d_range
        self.magnet = torch.where(done, self.peg_positions(), m_next)
        self.magnet_vel = torch.where(done, torch.zeros_like(vm), vm)
        self.d = torch.where(done, lo + (hi - lo) * torch.rand_like(self.d), self.d)
        return self._patch(obs), rew, terminated, truncated, info
