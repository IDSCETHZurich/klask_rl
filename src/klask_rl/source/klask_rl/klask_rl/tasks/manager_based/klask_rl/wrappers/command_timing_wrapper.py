import torch
from gymnasium import Wrapper


class CommandTimingWrapper(Wrapper):
    """Rig-like command timing and actuator randomisation on the velocity commands (sim-to-real report 2026-10-26).

    Per env and per peg, on the m/s commands in each player's own frame (4 columns: peg 1 x, y, peg 2 x, y):
      - hold: with probability ``hold_prob`` per step the previous applied command is applied again (the rig's
        commander repeats or drops 3-15% of the 50 Hz commands);
      - extra lag: a fractional delay ``f`` drawn per episode from ``lag_frac`` (fraction of one 20 ms step, e.g.
        0.75 = 15 ms): applied = (1 - f) * u_t + f * u_{t-1};
      - gain: a factor drawn per episode from ``gain`` (e.g. 0.95-1.05) on the applied command;
      - spike: with probability ``spike_prob`` per step and peg, that step's lag grows by ``spike_frac`` (capped at one
        step), e.g. 0.5 = +10 ms: a CAN reply timeout and re-send on the rig (2026-10-28, LATENCY=low: 0.004-0.9% of
        control steps depending on the motion, ~0.3% typical). Off (0) by default.
    The actuator model then sees these commands, so the policy has to tolerate what the learned model gets wrong.
    Delay and gain are redrawn at every reset of an env; the previous command restarts at zero then, as the actuator
    model's command history does.

    Placement: directly outside the actuator model (inside CommandWallBrakeWrapper, which brakes the command first,
    as the rig's commander does before its adapter and the arm).

    ``pegs`` limits the wrapper to those pegs (0 = Peg_1, 1 = Peg_2; tournament per-seat hardware); the other pegs'
    commands pass through unchanged.
    """

    def __init__(
        self, env, hold_prob=0.0, lag_frac=(0.0, 0.0), gain=(1.0, 1.0), pegs=(0, 1), spike_prob=0.0, spike_frac=0.5
    ):
        super().__init__(env)
        if not (0.0 <= hold_prob < 1.0 and 0.0 <= lag_frac[0] <= lag_frac[1] <= 1.0 and 0.0 < gain[0] <= gain[1]):
            raise ValueError(f"bad command timing: hold {hold_prob}, lag {lag_frac}, gain {gain}")
        if not (0.0 <= spike_prob < 1.0 and 0.0 <= spike_frac <= 1.0):
            raise ValueError(f"bad command timing spike: p {spike_prob}, frac {spike_frac}")
        self._n = int(env.unwrapped.num_envs)
        self._device = env.unwrapped.device
        self._hold = float(hold_prob)
        self._lag = (float(lag_frac[0]), float(lag_frac[1]))
        self._gain = (float(gain[0]), float(gain[1]))
        self._spike_p, self._spike_frac = float(spike_prob), float(spike_frac)
        self._prev_u = torch.zeros(self._n, 4, device=self._device)  # previous held command (after "hold")
        self._f = torch.zeros(self._n, 2, device=self._device)  # per env, per peg
        self._g = torch.ones(self._n, 2, device=self._device)
        self._cols = torch.tensor([peg in tuple(pegs) for peg in (0, 1)], device=self._device).repeat_interleave(2)
        self._draw(torch.arange(self._n, device=self._device))
        print(
            f"CommandTimingWrapper: hold p={self._hold}, extra lag {self._lag[0] * 20:.0f}-{self._lag[1] * 20:.0f} ms "
            f"(fraction of a 20 ms step), gain {self._gain[0]}-{self._gain[1]}, pegs {tuple(pegs)}, "
            f"spike p={self._spike_p} +{self._spike_frac * 20:.0f} ms"
        )

    def _draw(self, ids):
        k = int(ids.numel())
        lo, hi = self._lag
        self._f[ids] = lo + (hi - lo) * torch.rand(k, 2, device=self._device)
        lo, hi = self._gain
        self._g[ids] = lo + (hi - lo) * torch.rand(k, 2, device=self._device)
        self._prev_u[ids] = 0.0

    def apply(self, commands):
        """Commands (num_envs, 4) -> applied commands (new tensor); updates the held-command state."""
        u = commands
        if self._hold > 0.0:
            held = torch.rand(self._n, 2, device=self._device) < self._hold
            u = torch.where(held.repeat_interleave(2, dim=1), self._prev_u, u)
        f = self._f
        if self._spike_p > 0.0:
            spike = torch.rand(self._n, 2, device=self._device) < self._spike_p
            f = torch.where(spike, (f + self._spike_frac).clamp(max=1.0), f)
        f = f.repeat_interleave(2, dim=1)
        g = self._g.repeat_interleave(2, dim=1)
        out = g * ((1.0 - f) * u + f * self._prev_u)
        self._prev_u = u.detach().clone()
        return torch.where(self._cols, out, commands)

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._draw(torch.arange(self._n, device=self._device))
        return obs, info

    def step(self, actions, *args, **kwargs):
        obs, rew, terminated, truncated, info = self.env.step(self.apply(actions), *args, **kwargs)
        done = (terminated | truncated).nonzero(as_tuple=True)[0]
        if done.numel():
            self._draw(done)
        return obs, rew, terminated, truncated, info
