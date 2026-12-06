"""Small random image shifts (env.image_shift; built 2026-11-18 for the new recipe; OFF unless enabled).

A training augmentation for the policy images: each image key (default image and opponent_image) of each env is
shifted by an integer (dx, dy) in [-max_px, +max_px] pixels, drawn per episode (per_step: a new draw every step), with
the border pixels repeated (the image edge is the board's wall). It stands for a camera / board-warp calibration offset
of a few pixels on the rig (3 px of 128 = ~10 mm). The draws come from the wrapper's own generator (seeded from
env.seed), so the env's other random streams are untouched.

Placement (train_dreamer.py): just inside the observation delay, so the delayed images are the shifted ones. Training
only, like the other image augmentations (the evaluation env has none).
Off (block absent or enable false): the wrapper is not built.
"""

from __future__ import annotations

import torch
from gymnasium import Wrapper


def image_shift_block(env_config) -> dict | None:
    raw = env_config.get("image_shift", None) if hasattr(env_config, "get") else getattr(env_config, "image_shift", None)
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
    out = {"max_px": int(raw.get("max_px", 3)), "per_step": bool(raw.get("per_step", False)),
           "keys": list(raw.get("keys", ("image", "opponent_image")))}
    if not 0 <= out["max_px"] <= 16:
        raise ValueError(f"env.image_shift.max_px must be in [0, 16], got {out['max_px']}")
    return out


class ImageShiftWrapper(Wrapper):
    def __init__(self, env, max_px: int = 3, per_step: bool = False, keys=("image", "opponent_image"), seed: int = 0):
        super().__init__(env)
        u = env.unwrapped
        self.n, self.dev = int(u.num_envs), u.device
        self.max_px, self.per_step, self.keys = int(max_px), bool(per_step), tuple(keys)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed) + 104729)
        self.shift = torch.zeros(self.n, len(self.keys), 2, dtype=torch.long)  # (env, key, [dy, dx])
        self._idx = None
        print(f"ImageShiftWrapper: keys {list(self.keys)}, integer shifts in [-{self.max_px}, {self.max_px}] px, "
              f"{'every step' if self.per_step else 'one per episode'}, edge pixels repeated", flush=True)

    def _draw(self, ids):
        if len(ids):
            self.shift[ids] = torch.randint(-self.max_px, self.max_px + 1, (len(ids), len(self.keys), 2), generator=self.gen)

    def _apply(self, obs):
        if not isinstance(obs, dict):
            return obs
        out = dict(obs)
        sh = self.shift.to(self.dev)
        for k_i, key in enumerate(self.keys):
            img = obs.get(key)
            if img is None or img.dim() != 4:
                continue
            n, h, w = img.shape[0], img.shape[1], img.shape[2]
            ys = (torch.arange(h, device=self.dev)[None, :] - sh[:n, k_i, 0:1]).clamp(0, h - 1)  # (n, h)
            xs = (torch.arange(w, device=self.dev)[None, :] - sh[:n, k_i, 1:2]).clamp(0, w - 1)  # (n, w)
            rows = torch.gather(img, 1, ys[:, :, None, None].expand(n, h, w, img.shape[3]))
            out[key] = torch.gather(rows, 2, xs[:, None, :, None].expand(n, h, w, img.shape[3]))
        return out

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._draw(torch.arange(self.n))
        return self._apply(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.per_step:
            self._draw(torch.arange(self.n))
        else:
            done = (terminated | truncated).nonzero(as_tuple=True)[0].cpu()
            self._draw(done)
        return self._apply(obs), reward, terminated, truncated, info
