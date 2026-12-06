import gymnasium as gym
import torch
from gymnasium import Wrapper


class OwnStateObservationWrapper(Wrapper):
    """Keep only each player's own peg in the state observations (images plus the own peg's state,
    estimated from the motor encoders; no ball, no opponent).

    obs["policy"] and obs["opponent"] (each player's own frame) are cut to their first 4 columns, the own peg's
    position and velocity [x, y, vx, vy]. Self-play feeds obs["opponent"] to the opponent's encoder and trajectory
    mirroring swaps the two keys, so both seats see the same kind of input. The pre-reset observations of finished
    games (info["terminal_obs"], used by the self-play opponent) are cut too.

    Optional encoder-like errors (the rig's /left_player_encoder_state, measured 2026-10-26 by the rig session):
      - vel_lag_frac: velocity = (1 - f) v_t + f v_{t-1} (finite difference of reads every ~10 ms: ~8 ms lag = 0.4);
      - vel_noise_std [m/s] per step (0.013 measured);
      - pos_bias [m]: a per-game offset uniform in [-b, b] per axis (the magnet-vs-camera calibration offset, 4-5 mm);
      - pos_noise_std [m] per step.

    Placement: outside every wrapper that needs the full state (actuator model, wall brake, collision avoidance,
    opponent reward) and outside ObservationDelayWrapper; with that wrapper's delayed_keys limited to the images,
    the own state is the true, undelayed one (plus the errors above), like the rig's encoder estimate.

    ``out_keys`` (evaluation, scripts/tournament): write the cut (and errored) own states into these two new keys
    (seat 0, seat 1) and leave obs["policy"] / obs["opponent"], the observation space and info untouched, so other
    agents keep the full state. Then place it INSIDE ObservationDelayWrapper and list the keys in its skip_keys.
    """

    def __init__(
        self, env, n=4, vel_lag_frac=0.0, vel_noise_std=0.0, pos_bias=0.0, pos_noise_std=0.0, out_keys=None
    ):
        super().__init__(env)
        self._n = int(n)
        self._lag = float(vel_lag_frac)
        self._vel_noise = float(vel_noise_std)
        self._pos_bias = float(pos_bias)
        self._pos_noise = float(pos_noise_std)
        self._noisy = self._lag > 0 or self._vel_noise > 0 or self._pos_bias > 0 or self._pos_noise > 0
        if self._noisy and self._n != 4:
            raise ValueError("encoder-like errors need the 4 own-peg columns [x, y, vx, vy]")
        u = env.unwrapped
        self._num_envs, self._device = int(u.num_envs), u.device
        self._bias = torch.zeros(self._num_envs, 2, 2, device=self._device)  # env, seat, axis
        self._prev_v = None  # env, seat, axis
        self._out_keys = None if out_keys is None else tuple(out_keys)
        if self._out_keys is not None and len(self._out_keys) != 2:
            raise ValueError(f"out_keys needs one key per seat, got {out_keys}")
        # The Dreamer adapter builds the encoder from single_observation_space: cut the declared shapes too.
        spaces = u.single_observation_space.spaces
        for key in ("policy", "opponent") if self._out_keys is None else ():
            if key in spaces:
                box = spaces[key]
                spaces[key] = gym.spaces.Box(
                    low=box.low.reshape(-1)[: self._n], high=box.high.reshape(-1)[: self._n], dtype=box.dtype
                )
        target = "obs['policy'] / obs['opponent'] cut" if self._out_keys is None else f"copied into {list(self._out_keys)}"
        print(
            f"OwnStateObservationWrapper: {target} to the own peg's {self._n} columns; "
            f"encoder errors: velocity lag {self._lag:.2f} step, velocity noise {self._vel_noise} m/s, "
            f"position bias +-{self._pos_bias} m per game, position noise {self._pos_noise} m"
        )

    def _cut(self, obs):
        if self._out_keys is not None:
            obs = dict(obs)
            for key, out in zip(("policy", "opponent"), self._out_keys):
                obs[out] = obs[key][:, : self._n]
            return obs
        for key in ("policy", "opponent"):
            if key in obs:
                obs[key] = obs[key][:, : self._n]
        return obs

    def _draw_bias(self, ids):
        self._bias[ids] = (2.0 * torch.rand(int(ids.numel()), 2, 2, device=self._device) - 1.0) * self._pos_bias

    def _errors(self, obs, done=None):
        """Apply encoder-like errors to the cut own states (both seats)."""
        if not self._noisy:
            return obs
        keys = ("policy", "opponent") if self._out_keys is None else self._out_keys
        state = torch.stack([obs[keys[0]], obs[keys[1]]], dim=1)  # env, seat, 4
        pos, vel = state[..., 0:2], state[..., 2:4]
        if self._prev_v is None:
            self._prev_v = vel.clone()
        if done is not None and done.numel():
            self._prev_v[done] = vel[done]
        v_obs = (1.0 - self._lag) * vel + self._lag * self._prev_v
        self._prev_v = vel.clone()
        if self._vel_noise > 0:
            v_obs = v_obs + self._vel_noise * torch.randn_like(v_obs)
        p_obs = pos + self._bias
        if self._pos_noise > 0:
            p_obs = p_obs + self._pos_noise * torch.randn_like(p_obs)
        out = torch.cat([p_obs, v_obs], dim=-1)
        obs[keys[0]], obs[keys[1]] = out[:, 0].contiguous(), out[:, 1].contiguous()
        return obs

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._draw_bias(torch.arange(self._num_envs, device=self._device))
        self._prev_v = None
        return self._errors(self._cut(obs)), info

    def step(self, actions, *args, **kwargs):
        obs, rew, terminated, truncated, info = self.env.step(actions, *args, **kwargs)
        done = (terminated | truncated).nonzero(as_tuple=True)[0]
        if done.numel():
            self._draw_bias(done)
        if self._out_keys is None and isinstance(info, dict) and isinstance(info.get("terminal_obs"), dict):
            info["terminal_obs"] = self._cut(dict(info["terminal_obs"]))
        return self._errors(self._cut(obs), done), rew, terminated, truncated, info
