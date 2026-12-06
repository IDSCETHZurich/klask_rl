"""Real-table fine-tune (realft, 2026-11-01): fixed real episodes mixed into the sampled training batches.

Design (realft/FORMAT.md): the normal online fine-tune keeps running (the
sim, its replay buffer and self-play are unchanged); every update batch gets ``real_rows`` of its rows from fixed
real-table episodes (converted rig recordings) instead of from the sim buffer. The sim buffer is built with
``batch_size - real_rows / 2`` windows; with trajectory mirroring those give ``2 * batch_size - real_rows`` rows, so a
batch keeps its ``2 * batch_size`` rows, the micro-batch split, the compiled shapes and the number of updates.

Real rows:
- are never mirrored (the human's actions are unknown);
- have opponent_action 0 (= the sim's opponent-dropout windows, p 0.5 in training), opponent_reward from the human's
  side, and opponent_image = the 180-degree rotation of the unpadded board image, padded (as the sim renders it);
- start from the zero RSSM state with is_first forced at the window start (as the sim's mirrored rows);
- are spread evenly over the micro-batches (a fixed interleaving permutation), because the return-normalisation EMA
  and the Barlow statistics are computed per micro-batch.
Windows: ``batch_length + 1`` consecutive valid rows of the real stream (all files' valid rows concatenated; every
episode starts with is_first, so windows may cross episode boundaries like the sim's crossing sampler); a fraction
``terminal_frac`` is anchored so that a terminal row lies at offset >= ``min_offset`` inside the window.
A held-out part of every file (the last ``val_fraction`` of its valid rows) is never trained on; world-model losses
on fixed train and held-out windows are logged as realft/* (diagnostics only).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import numpy as np
import torch
from tensordict import TensorDict

H_IMG, W_IMG = 126, 96  # the sprite render size inside the 128 x 128 model input (top-left, zero padded)


def opponent_view(image: torch.Tensor) -> torch.Tensor:
    """(..., 128, 128, 3) padded player image -> the opponent's image as the sim makes it: rot180 of the unpadded
    126 x 96 render, padded again at the bottom / right."""
    out = torch.zeros_like(image)
    out[..., :H_IMG, :W_IMG, :] = torch.flip(image[..., :H_IMG, :W_IMG, :], dims=(-3, -2))
    return out


class RealEpisodes:
    """Fixed real episodes (realft/FORMAT.md npz files) held in CPU memory."""

    def __init__(self, episodes_dir: str, batch_length: int, terminal_frac: float = 0.25, min_offset: int = 8,
                 val_fraction: float = 0.1, seed: int = 0, files: list | None = None,
                 exclude_sources: list | None = None, allow_excluded: bool = False, stall_mode: str = "split",
                 allow_manifest: str | None = None, allow_override: list | None = None):
        self.T = int(batch_length)
        # stall_mode: "split" (default, decided 2026-11-01): a break (removed stall step) restarts the RSSM (is_first),
        # so all rows stay usable and no window learns a transition across the stale-image gap; "exclude": no window
        # spans a break (costs 35-48% of window starts in g27-g29)
        if stall_mode not in ("exclude", "split"):
            raise ValueError(f"realft.stall_mode must be 'exclude' or 'split', got {stall_mode!r}")
        self.stall_mode = stall_mode
        self.terminal_frac = float(terminal_frac)
        self.min_offset = int(min_offset)
        paths = sorted(files) if files else sorted(p for d in str(episodes_dir).split(":") if d
                                                   for p in glob.glob(os.path.join(d, "*.npz")))
        if not paths:
            raise FileNotFoundError(f"realft: no real episode files (*.npz) in {episodes_dir}")
        parts = {"train": [], "val": []}
        self.files = []
        ep_offset = 0
        # Data rule (rig protocol section 11, pre-registered): the KL test set (g28, g29) and every serve-test bag are never
        # training data. A file whose path or recorded source matches realft.exclude_sources is refused, unless
        # realft.allow_excluded (format / plumbing checks only, e.g. the CPU test).
        excl = [x for x in (exclude_sources or []) if x]
        self.excluded_loaded = []
        # 2026-11-05 (rig data split rule, rig-test 44f2dc4): with allow_manifest ONLY the files it lists train, each with its
        # recorded sha256, whatever their names say. Substring matching alone cannot catch a file named by a short label
        # (e.g. r1v7k_...), whose source path does not contain the bag name. A date-prefix exclude in allow_override
        # (play_left_20261105_) is lifted only for a listed file whose path or source contains "loop_r2".
        allowed = None
        override = [x for x in (allow_override or []) if x]
        if allow_manifest:
            with open(allow_manifest) as f:
                allowed = {e["file"]: e["sha256"] for e in json.load(f)["files"]}
            missing = sorted(set(allowed) - {os.path.basename(p) for p in paths})
            if missing:
                raise ValueError(f"realft: allow_manifest {allow_manifest} lists files not in the episode dirs: {missing}")
            print(f"realft: allow_manifest {allow_manifest}: {len(allowed)} files, all present", flush=True)
        for p in paths:
            if allowed is not None:
                name = os.path.basename(p)
                if name not in allowed:
                    raise ValueError(f"realft: {p} is not in allow_manifest {allow_manifest}; refused")
                with open(p, "rb") as f:
                    sha = hashlib.sha256(f.read()).hexdigest()
                if sha != allowed[name]:
                    raise ValueError(f"realft: {p} sha256 {sha} differs from allow_manifest {allowed[name]}; refused")
            d = np.load(p, allow_pickle=False)
            src = json.loads(str(d["meta"])).get("source", "") if "meta" in d.files else ""
            hit = [x for x in excl if x in p or x in src]
            if allowed is not None and any(tag in p or tag in src for tag in ("loop_r2", "loop_vs")):
                hit = [x for x in hit if x not in override]
            if hit:
                if not allow_excluded:
                    raise ValueError(f"realft: {p} (source {src}) matches excluded sources {hit} (KL test set / serve "
                                     "tests are never training data); remove it from realft.episodes_dir")
                self.excluded_loaded.append(p)
                print(f"realft WARNING: loading excluded file {p} ({hit}) because realft.allow_excluded is set: "
                      "format / plumbing check only, never a training round", flush=True)
            v = d["valid"].astype(bool)
            idx = np.flatnonzero(v)
            if len(idx) == 0:
                continue
            n_val = int(round(len(idx) * float(val_fraction)))
            cut = len(idx) - n_val
            info = {"file": p, "valid_rows": int(len(idx)), "val_rows": n_val,
                    "terminals": int(d["is_terminal"][idx].sum()),
                    "format_version": str(d["format_version"]) if "format_version" in d.files else "?"}
            self.files.append(info)
            for name, sel in (("train", idx[:cut]), ("val", idx[cut:])):
                if len(sel) == 0:
                    continue
                rec = {k: d[k][sel] for k in ("image", "action", "reward", "opponent_reward", "is_first",
                                               "is_terminal", "is_last", "episode", "opponent_action")}
                # realft-1.1: break_before = a removed stall step lies between this row and the previous one
                rec["break_before"] = (d["break_before"][sel].astype(bool).copy() if "break_before" in d.files
                                       else np.zeros(len(sel), bool))
                rec["is_first"] = rec["is_first"].copy()
                rec["is_first"][0] = True  # every part starts a fresh episode (the val part may start mid-episode)
                rec["break_before"][0] = False
                if stall_mode == "split":
                    rec["is_first"] |= rec["break_before"]
                    rec["break_before"][:] = False
                rec["episode"] = -(1 + ep_offset + rec["episode"].astype(np.int64))  # negative: real episodes
                parts[name].append(rec)
            ep_offset += int(d["episode"][idx].max()) + 1
        self.streams = {}
        for name, recs in parts.items():
            if not recs:
                self.streams[name] = None
                continue
            cat = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
            n = len(cat["action"])
            s = {
                "image": torch.from_numpy(cat["image"]).to(torch.uint8),
                "action": torch.from_numpy(cat["action"]).float().reshape(n, -1),
                "opponent_action": torch.from_numpy(cat["opponent_action"]).float().reshape(n, -1),
                "reward": torch.from_numpy(cat["reward"]).float().reshape(n, 1),
                "opponent_reward": torch.from_numpy(cat["opponent_reward"]).float().reshape(n, 1),
                "is_first": torch.from_numpy(cat["is_first"]).bool().reshape(n, 1),
                "is_terminal": torch.from_numpy(cat["is_terminal"]).bool().reshape(n, 1),
                "is_last": torch.from_numpy(cat["is_last"]).bool().reshape(n, 1),
                "episode": torch.from_numpy(cat["episode"]).to(torch.int32).reshape(n),
            }
            # window rows start .. start + T; no window may span a break (rows k-1 and k both inside)
            allowed = np.zeros(max(n - self.T, 0), bool)
            allowed[:] = True
            for k in np.flatnonzero(cat["break_before"]):
                allowed[max(0, k - self.T):min(k, len(allowed))] = False
            starts = np.flatnonzero(allowed)
            term = np.flatnonzero(cat["is_terminal"].reshape(-1))
            # anchored starts: the terminal row lies at window row in [min_offset + 1, T] (data rows 1..T)
            anch = [t - k for t in term for k in range(self.min_offset + 1, self.T + 1)
                    if 0 <= t - k <= n - self.T - 1 and allowed[t - k]]
            s["breaks"] = int(cat["break_before"].sum())
            s["allowed_start_frac"] = float(allowed.mean()) if len(allowed) else 0.0
            s["starts"] = torch.as_tensor(starts, dtype=torch.long)
            s["anchored"] = torch.as_tensor(sorted(set(anch)), dtype=torch.long)
            s["n"] = n
            self.streams[name] = s
        if self.streams.get("train") is None or self.streams["train"]["n"] <= self.T:
            raise ValueError(f"realft: fewer than {self.T + 1} valid training rows in {episodes_dir}")
        self.gen = torch.Generator().manual_seed(int(seed))

    def summary(self) -> dict:
        out = {"files": self.files, "excluded_loaded_for_plumbing_only": self.excluded_loaded, "stall_mode": self.stall_mode}
        for name, s in self.streams.items():
            if s is not None:
                out[f"{name}_rows"] = int(s["n"])
                out[f"{name}_terminals"] = int(s["is_terminal"].sum())
                out[f"{name}_episodes"] = int(s["is_first"].sum())
                out[f"{name}_anchored_starts"] = int(len(s["anchored"]))
                out[f"{name}_breaks"] = s["breaks"]
                out[f"{name}_allowed_start_frac"] = round(s["allowed_start_frac"], 4)
        return out

    def draw_starts(self, n: int, part: str = "train", gen: torch.Generator | None = None) -> torch.Tensor:
        s = self.streams[part]
        g = gen if gen is not None else self.gen
        k_anch = int(round(n * self.terminal_frac)) if len(s["anchored"]) else 0
        out = []
        if k_anch:
            out.append(s["anchored"][torch.randint(len(s["anchored"]), (k_anch,), generator=g)])
        if n - k_anch:
            out.append(s["starts"][torch.randint(len(s["starts"]), (n - k_anch,), generator=g)])
        return torch.cat(out)

    def windows(self, starts: torch.Tensor, like: TensorDict, part: str = "train"):
        """Training rows (n, T) shaped and typed like ``like`` (a sim sample, after the action shift), plus the zero
        initial state. Keys the real data does not have are zero (policy/opponent state vectors, event, opp_phase,
        stored latents)."""
        s = self.streams[part]
        n, T = len(starts), self.T
        rows = starts[:, None] + torch.arange(T + 1)[None]  # (n, T+1)
        data_rows = rows[:, 1:]
        dev = like.device
        out = {}
        for key in like.keys():
            ref = like[key]
            shape = (n, T, *ref.shape[2:])
            if key == "image":
                v = s["image"][data_rows]
            elif key == "opponent_image":
                v = opponent_view(s["image"][data_rows])
            elif key == "action":
                v = s["action"][rows[:, :-1]]  # the action that led to each data row (row t holds a_t)
            elif key == "opponent_action":
                # 2026-11-05: robot-vs-robot rows hold o_{t-1}, the other robot's raw actor output that led to this row's
                # image (the sim's aligned timing); human games hold zeros, as the sim's dropout windows.
                v = s["opponent_action"][data_rows]
            elif key in ("reward", "opponent_reward", "is_first", "is_terminal", "is_last"):
                v = s[key][data_rows]
            elif key == "episode":
                v = s["episode"][data_rows]
            else:
                v = torch.zeros(shape)
            out[key] = v.reshape(shape).to(dtype=ref.dtype)
        td = TensorDict(out, batch_size=(n, T)).to(dev)
        td["is_first"][:, 0] = True  # zero start state (as the sim's mirrored rows)
        return td

    def sample(self, n: int, like: TensorDict, part: str = "train", gen: torch.Generator | None = None):
        return self.windows(self.draw_starts(n, part, gen), like, part)

    def template(self, device="cpu") -> TensorDict:
        """A (1, T) TensorDict with the keys the world model reads (diagnostics; the trainer uses sim samples)."""
        T = self.T
        return TensorDict({
            "image": torch.zeros(1, T, *self.streams["train"]["image"].shape[1:], dtype=torch.uint8),
            "action": torch.zeros(1, T, 2), "opponent_action": torch.zeros(1, T, 2),
            "reward": torch.zeros(1, T, 1), "is_first": torch.zeros(1, T, 1, dtype=torch.bool),
            "is_terminal": torch.zeros(1, T, 1, dtype=torch.bool), "is_last": torch.zeros(1, T, 1, dtype=torch.bool),
        }, batch_size=(1, T)).to(device)


def _interleave_perm(n_sim: int, n_real: int, micro: int) -> torch.Tensor:
    """A fixed permutation of [sim rows..., real rows...] that spreads the real rows evenly over the micro-batches."""
    total = n_sim + n_real
    n_mb = total // micro
    per = [n_real // n_mb + (1 if i < n_real % n_mb else 0) for i in range(n_mb)]
    sim_it, real_it = iter(range(n_sim)), iter(range(n_sim, total))
    order = []
    for k in per:
        order += [next(real_it) for _ in range(k)] + [next(sim_it) for _ in range(micro - k)]
    return torch.as_tensor(order, dtype=torch.long)


def install(sim_buffer, real: RealEpisodes, real_rows: int, micro_batch_size: int):
    """Patch ``sim_buffer`` (instance attributes only) so that sample() returns sim rows + ``real_rows`` real rows,
    interleaved over the micro-batches; update()/update_priorities() see the sim rows in their original order."""
    orig_sample, orig_update = sim_buffer.sample, sim_buffer.update
    orig_prio = getattr(sim_buffer, "update_priorities", None)
    state = {"perm": None, "inv": None, "n_sim": None, "n_orig": None, "draws": 0}

    def sample():
        out = orig_sample()
        if out is None:
            return None
        data, index, initial, opp_initial = out
        n_orig = sim_buffer._original_batch_size  # sim windows before mirroring
        rd = real.sample(real_rows, data)
        state["draws"] += 1
        z0 = torch.zeros((real_rows, *initial[0].shape[1:]), dtype=initial[0].dtype, device=initial[0].device)
        z1 = torch.zeros((real_rows, *initial[1].shape[1:]), dtype=initial[1].dtype, device=initial[1].device)
        comb = torch.cat([data, rd], dim=0)
        init = (torch.cat([initial[0], z0]), torch.cat([initial[1], z1]))
        opp = None
        if opp_initial is not None:
            opp = (torch.cat([opp_initial[0], torch.zeros_like(z0)]), torch.cat([opp_initial[1], torch.zeros_like(z1)]))
        if state["perm"] is None or len(state["perm"]) != comb.shape[0]:
            state["perm"] = _interleave_perm(data.shape[0], real_rows, micro_batch_size).to(comb.device)
            state["inv"] = torch.argsort(state["perm"])
        p = state["perm"]
        state["n_sim"], state["n_orig"] = data.shape[0], n_orig
        if state["draws"] == 1:  # once: what a mixed batch looks like
            print(f"realft batch: {data.shape[0]} sim rows ({n_orig} windows, mirrored) + {real_rows} real rows = "
                  f"{comb.shape[0]} rows x {comb.shape[1]} steps; micro-batches of {micro_batch_size} get real rows at "
                  f"{[int(i) for i in torch.nonzero(p >= data.shape[0]).flatten()]}; keys "
                  f"{sorted((k, str(comb[k].dtype), tuple(comb[k].shape[2:])) for k in comb.keys())}; real reward "
                  f"values {sorted(set(rd['reward'].flatten().tolist()))}, real is_first rows {int(rd['is_first'].sum())}",
                  flush=True)
        sim_buffer._original_batch_size = comb.shape[0]  # Dreamer.update passes all rows back; un-permuted below
        comb = comb[p]
        init = (init[0][p], init[1][p])
        if opp is not None:
            opp = (opp[0][p], opp[1][p])
        return comb, index, init, opp

    def _sim_rows(x):
        if state["inv"] is None or x.shape[0] != len(state["inv"]):
            return x
        return x[state["inv"].to(x.device)][: state["n_sim"]]

    def update(index, stoch, deter):
        s, d = _sim_rows(stoch), _sim_rows(deter)
        return orig_update(index, s[: state["n_orig"]], d[: state["n_orig"]])

    sim_buffer.sample = sample
    sim_buffer.update = update
    if orig_prio is not None:
        sim_buffer.update_priorities = lambda index, stats: orig_prio(index, _sim_rows(stats))
    sim_buffer._realft = {"real": real, "real_rows": real_rows, "state": state}
    return sim_buffer


def replay_ratio(sim_buffer) -> dict:
    """Real-data reuse so far: real windows drawn x window length / real training rows."""
    rf = getattr(sim_buffer, "_realft", None)
    if rf is None:
        return {}
    r, st = rf["real"], rf["state"]
    n = r.streams["train"]["n"]
    return {"realft/updates_with_real": st["draws"], "realft/real_replay_ratio": st["draws"] * rf["real_rows"] * r.T / n}


@torch.no_grad()
def wm_diagnostics(agent, real: RealEpisodes, part: str, n: int = 8, seed: int = 1234) -> dict:
    """World-model losses on fixed real windows (diagnostics only; no gradient, no optimiser): KL (dyn/rep as in
    training), image NLL and pixel MSE of the visualisation decoder, reward NLL, continue NLL, and the predicted reward
    at real terminal rows. Same windows every call (fixed generator)."""
    if real.streams.get(part) is None:
        return {}
    gen = torch.Generator().manual_seed(seed)
    starts = real.draw_starts(n, part, gen)
    dev = next(agent.encoder.parameters()).device
    data = real.windows(starts, real.template(dev), part)
    rssm = agent.rssm
    p = agent.preprocess(data.clone())
    initial = rssm.initial(n)
    dev_type = next(agent.encoder.parameters()).device.type
    from torch.amp import autocast

    with autocast(device_type=dev_type, dtype=agent._amp_dtype):
        embed = agent.encoder(p)
        if agent.opponent_separation:
            opp = p["opponent_action"]
            wm_action = torch.cat([p["action"], agent._opponent_input(opp, torch.ones_like(opp[..., :1]))], dim=-1)
        else:
            wm_action = p["action"]
        post_stoch, post_deter, post_logit = rssm.observe(embed, wm_action, initial, p["is_first"])[:3]
        _, prior_logit = rssm.prior(post_deter)
        dyn, rep = rssm.kl_loss(post_logit, prior_logit, agent.kl_free)
        feat = rssm.get_feat(post_stoch, post_deter)
        rew = agent.reward(feat)
        out = {"kl_dyn": float(dyn.float().mean()), "kl_rep": float(rep.float().mean()),
               "rew_nll": float((-rew.log_prob(p["reward"].float())).float().mean()),
               "con_nll": float((-agent.cont(feat).log_prob(1.0 - p["is_terminal"].float())).float().mean())}
        if getattr(agent, "decoder", None) is not None:
            dists = agent.decoder(post_stoch, post_deter)
            if "image" in dists:
                d = dists["image"]
                out["image_nll"] = float((-d.log_prob(p["image"])).float().mean())
                pred = d.mode() if hasattr(d, "mode") else d.mean
                out["image_mse"] = float(((pred.float() - p["image"].float()) ** 2).mean())
        term = p["is_terminal"].reshape(n, -1).bool()
        if bool(term.any()):
            pr = rew.mode().reshape(n, -1)
            out["rew_pred_at_terminal"] = float(pr[term].float().mean())
            out["rew_true_at_terminal"] = float(p["reward"].reshape(n, -1)[term].float().mean())
    return {f"realft/{part}_{k}": v for k, v in out.items()}
