import torch
from gymnasium import Wrapper


class ObservationDelayWrapper(Wrapper):
    """Hand the agents observations from ``delay`` env steps ago (camera latency).

    On the real 5-bar table every observation comes from the camera: the peg
    position reaches the policy ~55 ms after the encoders see it, and the
    filtered velocity ~100 ms after (2026-10-23 play bags). An actuator model
    trained on encoder data (create_dataset.py --state-source encoder) moves the
    simulated peg without that delay, so the delay belongs here, on what the
    agents see.

    The delay is drawn per env at every reset, uniformly from
    ``[min_steps, max_steps]`` env steps (20 ms each at the default
    decimation). Every tensor in the observation dict whose first dimension is
    ``num_envs`` is delayed together, images included, so state and pixels
    stay consistent. Rewards, terminations and the physics use the true state.

    Optional camera freezes: the old camera pipeline stalled ~1.6 times a
    second for ~80 ms (2026-10-23 bags). With ``freeze_prob`` > 0 an env that
    is not frozen starts a freeze with that probability per step; it then
    keeps showing the same observation for ``freeze_steps`` more steps.

    Wrap it OUTSIDE ActuatorModelWrapper (which needs the true peg velocity)
    and INSIDE the opponent / self-play wrappers (so the opponent sees delayed
    observations too).

    ``step_probs`` (optional, one weight per delay in [min_steps, max_steps])
    draws the delay with those weights instead of uniformly; e.g. [0.75, 0.25]
    for 1-2 steps puts the mean near the rig's measured ~23 ms (2026-10-26).

    ``keys`` limits the delay to those observation keys (default: every
    per-env tensor). Pass it when wrappers below add non-observation entries
    to the dict, e.g. OpponentRewardWrapper's ``opponent_reward``, which must
    stay aligned with the step that earned it.

    ``skip_keys`` keeps those keys undelayed (also when ``keys`` is None), e.g. the encoder own-state copies of
    OwnStateObservationWrapper(out_keys=...) in the tournament env.
    """

    def __init__(
        self, env, min_steps: int, max_steps: int, freeze_prob: float = 0.0, freeze_steps: int = 0, keys=None,
        step_probs=None, skip_keys=(),
    ):
        super().__init__(env)
        if not 0 <= int(min_steps) <= int(max_steps):
            raise ValueError(f"need 0 <= min_steps <= max_steps, got {min_steps}, {max_steps}")
        if not (0.0 <= float(freeze_prob) <= 1.0 and int(freeze_steps) >= 0):
            raise ValueError(f"need 0 <= freeze_prob <= 1 and freeze_steps >= 0, got {freeze_prob}, {freeze_steps}")
        self.min_steps = int(min_steps)
        self.max_steps = int(max_steps)
        self.freeze_prob = float(freeze_prob) if int(freeze_steps) > 0 else 0.0
        self.freeze_steps = int(freeze_steps)
        self.keys = None if keys is None else tuple(keys)
        self.skip_keys = tuple(skip_keys or ())
        self._step_probs = None
        if step_probs is not None:
            probs = [float(p) for p in step_probs]
            if len(probs) != self.max_steps - self.min_steps + 1 or min(probs) < 0 or sum(probs) <= 0:
                raise ValueError(f"step_probs needs one non-negative weight per delay {self.min_steps}..{self.max_steps}, got {probs}")
            self._step_probs = torch.tensor(probs, dtype=torch.float32) / sum(probs)
        self._size = self.max_steps + self.freeze_steps + 1
        self._num_envs = int(env.unwrapped.num_envs)
        self._buffers = None  # key -> (size, num_envs, ...) ring buffer
        self._head = 0
        self.delay_steps = None  # (num_envs,) current delay per env
        self._freeze_age = None  # (num_envs,) steps into the current freeze, -1 = live
        step_ms = getattr(env.unwrapped, "step_dt", float("nan")) * 1000.0
        print(
            f"ObservationDelayWrapper: {self.min_steps}-{self.max_steps} steps "
            f"({self.min_steps * step_ms:.0f}-{self.max_steps * step_ms:.0f} ms), "
            f"freeze p={self.freeze_prob:.3f} x {self.freeze_steps} steps, num_envs={self._num_envs}, "
            f"keys={'all' if self.keys is None else list(self.keys)}"
            f"{f' except {list(self.skip_keys)}' if self.skip_keys else ''}, "
            f"step probs={'uniform' if self._step_probs is None else [round(float(p), 3) for p in self._step_probs]}"
        )

    # -- buffer helpers ------------------------------------------------------

    def _delayed_items(self, obs):
        """(key, tensor) pairs of ``obs`` that carry one row per env."""
        items = obs.items() if isinstance(obs, dict) else [(None, obs)]
        return [
            (k, v)
            for k, v in items
            if (self.keys is None or k in self.keys)
            and k not in self.skip_keys
            and torch.is_tensor(v)
            and v.dim() >= 1
            and v.shape[0] == self._num_envs
        ]

    def _sample(self, n, device):
        if self._step_probs is None:
            return torch.randint(self.min_steps, self.max_steps + 1, (n,), device=device)
        idx = torch.multinomial(self._step_probs.to(device), n, replacement=True)
        return self.min_steps + idx

    def _fill(self, obs, env_ids=None):
        """Set every slot of ``env_ids`` (default: all envs) to ``obs`` and redraw their delay."""
        for key, value in self._delayed_items(obs):
            buf = self._buffers[key]
            if env_ids is None:
                buf[:] = value.unsqueeze(0)
            else:
                buf[:, env_ids] = value[env_ids].unsqueeze(0)
        if env_ids is None:
            self.delay_steps = self._sample(self._num_envs, self._device)
            self._freeze_age = torch.full((self._num_envs,), -1, dtype=torch.long, device=self._device)
        else:
            self.delay_steps[env_ids] = self._sample(int(env_ids.numel()), self._device)
            self._freeze_age[env_ids] = -1

    def _read(self, obs):
        """``obs`` with every delayed tensor replaced by its value ``delay_steps`` ago."""
        slots = (self._head - self.delay_steps - self._freeze_age.clamp(min=0)) % self._size
        envs = torch.arange(self._num_envs, device=self._device)
        out = dict(obs) if isinstance(obs, dict) else None
        for key, _ in self._delayed_items(obs):
            delayed = self._buffers[key][slots, envs]
            if out is None:
                return delayed
            out[key] = delayed
        return out if out is not None else obs

    # -- gymnasium API ---------------------------------------------------------

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        items = self._delayed_items(obs)
        self._device = items[0][1].device if items else torch.device("cpu")
        if self.keys is not None and {k for k, _ in items} != set(self.keys):
            raise KeyError(f"ObservationDelayWrapper: keys {list(self.keys)}, but the observations have {[k for k, _ in items]}")
        self._buffers = {k: torch.empty((self._size, *v.shape), dtype=v.dtype, device=v.device) for k, v in items}
        print("ObservationDelayWrapper delays: " + ", ".join(f"{k} {tuple(v.shape)} {v.dtype}" for k, v in items))
        self._head = 0
        self._fill(obs)
        return self._read(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._head = (self._head + 1) % self._size
        for key, value in self._delayed_items(obs):
            self._buffers[key][self._head] = value
        # Auto-reset envs return the new episode's first observation: start
        # their history there so no frame leaks across episodes.
        if self.freeze_prob > 0.0:
            frozen = self._freeze_age >= 0
            self._freeze_age[frozen] += 1
            self._freeze_age[self._freeze_age > self.freeze_steps] = -1
            live = self._freeze_age < 0
            start = live & (torch.rand(self._num_envs, device=self._device) < self.freeze_prob)
            self._freeze_age[start] = 0
        done = (terminated | truncated).nonzero(as_tuple=True)[0]
        if done.numel():
            self._fill(obs, done)
        return self._read(obs), reward, terminated, truncated, info
