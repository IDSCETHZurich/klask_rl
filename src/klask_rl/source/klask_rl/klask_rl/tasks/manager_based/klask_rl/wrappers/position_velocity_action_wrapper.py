import gymnasium as gym
import torch
from gymnasium import Wrapper


class PositionVelocityActionWrapper(Wrapper):
    """Policy actions = a target position AND a target velocity per player, as in the robot air-hockey papers,
    turned into the usual velocity command by a fixed PD-style law:

        command = v_des + kp * (p_des - p) / max_velocity      (normalised units, clipped to [-1, 1])

    Each player's 4 action columns in [-1, 1] are (p_x, p_y, v_x, v_y) in its own frame: p maps linearly onto the
    safe box of its half (x in box_x, y in box_y, metres), v is the desired velocity in units of max_velocity. p is
    the peg's TRUE own-frame position (the rig reads it from the motor encoders, nearly without delay), so this
    wrapper sits inside ObservationDelayWrapper and outside the hardware chain (VelocityScaleWrapper scales the
    command to m/s and applies the rate cap; the wall brake and the actuator model follow).

    The env's single_action_space becomes 8 columns (player 4 + opponent 4); DreamerSelfPlayWrapper halves it to
    the learner's 4.
    """

    def __init__(
        self,
        env,
        max_velocity,
        kp=10.0,
        box_x=(-0.15, 0.15),
        box_y=(-0.20, -0.03),
        pos_idx=slice(0, 2),
        obs_pos_unit=(1.0, 1.0),
    ):
        super().__init__(env)
        u = env.unwrapped
        space = u.single_action_space
        if space.shape[0] != 4:
            raise ValueError(f"PositionVelocityActionWrapper expects the 4-column velocity action space, got {space.shape}")
        u.single_action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=space.dtype)
        device = u.device
        self._lo = torch.tensor([box_x[0], box_y[0]], dtype=torch.float32, device=device)
        self._hi = torch.tensor([box_x[1], box_y[1]], dtype=torch.float32, device=device)
        self._kp = float(kp)
        self._vmax = float(max_velocity)
        self._pos_idx = pos_idx
        self._pos_unit = torch.tensor([float(v) for v in obs_pos_unit], dtype=torch.float32, device=device)
        self._pos = None  # (num_envs, 2 pegs, 2) true own-frame positions
        print(
            f"PositionVelocityActionWrapper: actions (p_x, p_y, v_x, v_y) per player, p over x {tuple(box_x)}, "
            f"y {tuple(box_y)} m, command = v + {self._kp}/s * (p - pos) / {self._vmax} m/s"
        )

    def _read(self, obs):
        self._pos = torch.stack(
            [obs[k][:, self._pos_idx] * self._pos_unit for k in ("policy", "opponent")], dim=1
        )

    def target_position(self, actions):
        a = actions.clamp(-1.0, 1.0).reshape(-1, 2, 4)
        return self._lo + (a[..., 0:2] + 1.0) * 0.5 * (self._hi - self._lo)

    def convert(self, actions):
        """(num_envs, 8) position/velocity actions -> (num_envs, 4) normalised velocity commands."""
        a = actions.clamp(-1.0, 1.0).reshape(-1, 2, 4)
        cmd = a[..., 2:4] + self._kp * (self.target_position(actions) - self._pos) / self._vmax
        return cmd.clamp(-1.0, 1.0).reshape(-1, 4)

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._read(obs)
        return obs, info

    def step(self, actions, *args, **kwargs):
        obs, rew, terminated, truncated, info = self.env.step(self.convert(actions), *args, **kwargs)
        self._read(obs)
        return obs, rew, terminated, truncated, info
