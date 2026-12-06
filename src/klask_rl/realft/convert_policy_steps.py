"""Convert rig policy-step exports to realft episode files (format: realft/FORMAT.md, version realft-1).

    python3 convert_policy_steps.py <out_dir> <policy_steps.npz> [...] [--side left] [--no-onset] [--force-v1]

Input (one per game): the rig session's policy-step export, preferably v2.1 (export_steps_v2.py v2.1: obs_image,
action_eq / action_raw, RSSM-reset sequences, events with event_phys = the step the sim would end on, stall_before,
validity), or v2 (terminals then at the camera flag's onset), else v1 (export_steps.py: t, image_bgr, cmd, status,
ball, ...; then this script makes the image, the sequences and the events itself).
v2.1 rules (2026-11-01, agreed with the rig session): a terminal sits on event_phys of codes 1-4 (code 3 = robot peg
in its own goal while still on the magnet: -20, terminal); codes 5 (peg off the magnet) and 6 (own goal after the peg
came off) are not terminals; the step after a player stall (stall_before) is invalid, which splits the episode there
(the next valid step starts a fresh RSSM sequence, so no training window contains the stall).
Output: <out_dir>/<input stem>.realft.npz + a summary line per file (and <out_dir>/convert_summary.json).
numpy only.
"""
import argparse
import json
import os
import sys

import numpy as np

VERSION = "realft-1.1"  # 1.1 (2026-11-01): + break_before (stall steps removed inside an episode)
CONVERTER = "convert_policy_steps 2026-11-01 v2.1"
VMAX, DV = 1.2, 0.37          # export envelope of the s2r12 policies (max_velocity, max_dv_per_step)
SIZE = 128                    # model input (env.size)
GAP_S = 0.1                   # a gap longer than this between policy steps ends a segment (player paused / reset)
# sim reward weights x step_dt (0.02 s): goal_scored +1000, goal_conceded -1000, player_in_goal -1000,
# opponent_in_goal 0 (terminal, no reward) -> stored rewards +-20 (checked in the ft_s2r12b_dynbp replay buffer)
R = 20.0
# v2 event code -> (reward, opponent_reward, camera status bit of the same event)
EVENTS = {1: (+R, -R, 4),    # robot scores (ball in the user goal)
          2: (-R, +R, 2),    # user scores (ball in the robot goal)
          3: (-R, 0.0, 8),   # robot peg in its own goal (player_in_goal)
          4: (0.0, -R, 16)}  # user peg in its own goal (opponent_in_goal: weight 0 for the robot, terminal)
BIT_TO_EVENT = {4: 1, 2: 2, 8: 3, 16: 4}
# Data rule (rig protocol section 11): the KL test set (g28, g29) and serve-test bags are never training data. They may be
# converted for format checks; the file is then marked, and the trainer refuses it (realft.exclude_sources).
EXCLUDED = ("g28_policy_steps", "g29_policy_steps", "play_left_20261030_123724", "play_left_20261030_125024", "serve")


def model_input(bgr, side="left"):
    """The player's encoder input x 255 (dreamer_inference._graph_step): BGR -> RGB, rot90 CCW (left) / CW (right),
    zero pad at the bottom and right to 128 x 128."""
    ego = np.rot90(bgr[..., ::-1], k=1 if side == "left" else -1, axes=(-3, -2))
    out = np.zeros((*ego.shape[:-3], SIZE, SIZE, 3), np.uint8)
    out[..., :ego.shape[-3], :ego.shape[-2], :] = ego
    return out


def action_equivalent(cmd, first, side="left"):
    """Ego-frame action that reproduces the published command exactly (and the rate limiter's state):
    swap(cmd) / VMAX (left; negated for right). Cap flags: 1 = the 0.37 m/s step cap bound (the raw target lay further
    along the same ray), 2 = the 1.2 m/s speed cap bound (|raw| >= 1 along the same direction)."""
    a = np.c_[cmd[:, 1], cmd[:, 0]] / VMAX
    if side == "right":
        a = -a
    prev = np.r_[[[0.0, 0.0]], cmd[:-1]]
    prev[first] = 0.0
    cap_dv = np.hypot(*(cmd - prev).T) >= DV - 1e-4
    cap_speed = (np.hypot(*cmd.T) >= VMAX - 1e-4) & ~cap_dv
    return a.astype(np.float32), (cap_dv * 1 + cap_speed * 2).astype(np.uint8)


def segments(valid, first, gap):
    """Maximal runs of valid rows that do not cross a sequence start or a gap: (start, end) inclusive."""
    out, s = [], None
    for i in range(len(valid)):
        brk = first[i] or gap[i]
        if s is not None and (not valid[i] or brk):
            out.append((s, i - 1)); s = None
        if valid[i] and s is None:
            s = i
    if s is not None:
        out.append((s, len(valid) - 1))
    return out


def convert(path, side="left", onset=True, force_v1=False):
    d = np.load(path, allow_pickle=False)
    keys = set(d.files)
    t = d["t"].astype(np.float64)
    n = len(t)
    gap_before = np.r_[np.inf, np.diff(t)]
    status = d["status"].astype(np.int64)
    meta = {"source": os.path.abspath(path), "converter": VERSION, "converter_version": CONVERTER, "side": side}
    hit = [x for x in EXCLUDED if x in os.path.abspath(path)]
    if hit:
        meta["excluded_source"] = hit
        print(f"NOTE: {path} is an excluded source {hit} (KL test set / serve test): format checks only, never training",
              file=sys.stderr)
    v2 = ("obs_image" in keys and "event" in keys and "is_first" in keys) and not force_v1
    v21 = v2 and "event_phys" in keys and "events" in keys and "stall_before" in keys
    meta["input"] = "v2.1" if v21 else ("v2" if v2 else "v1")
    if "export_version" in keys:
        meta["export_version"] = str(d["export_version"])
    if v2:
        image = d["obs_image"]
        chk = np.linspace(0, n - 1, 50).astype(int)
        meta["obs_image_matches_bgr"] = bool((model_input(d["image_bgr"][chk], side) == image[chk]).all())
        first = d["is_first"].astype(bool)
        action, capped = action_equivalent(d["cmd"], first, side)
        meta["action_eq_matches_v2"] = bool(np.allclose(action, d["action_eq"], atol=1e-5))
        if "action_raw" in keys:  # exact raw actor output (logging player from 2026-11-02, if the export carries it)
            raw = d["action_raw"].astype(np.float32)
            meta["action_source"] = "raw"
            meta["raw_vs_eq_mean_abs"] = float(np.abs(raw - action).mean())
            action = raw
        else:
            meta["action_source"] = "action_eq"
        valid = d["valid"].astype(bool).copy()
        ev = d["event"].astype(np.int64)
        term_rows = [] if v21 else [int(i) for i in np.flatnonzero((ev >= 1) & (ev <= 4))]
        seq_start = np.flatnonzero(first)
        events = []
        if v21:
            meta["events_table"] = {}
            for r in d["events"]:
                code, row_ev, row_phys = int(r[0]), int(r[4]), int(r[5])
                meta["events_table"][str(code)] = meta["events_table"].get(str(code), 0) + 1
                if 1 <= code <= 4:  # terminal on the step the sim would end on (camera flag 0.24-0.39 s later)
                    j = row_phys if row_phys >= 0 else row_ev
                    if row_phys < 0:
                        meta["terminal_without_event_phys"] = meta.get("terminal_without_event_phys", 0) + 1
                    events.append((j, code, row_ev))
            meta["terminal_rule"] = "event_phys"
        for i in term_rows:  # v2: move the terminal to the camera-flag onset of the same event (sim-like), if found
            code = int(ev[i])
            j = i
            if onset:
                s0 = seq_start[seq_start <= i].max()
                bit = EVENTS[code][2]
                lo = max(s0, int(np.searchsorted(t, t[i] - 1.6)))
                has = (status[lo:i + 1] & bit) > 0
                on = [lo + k for k in range(len(has)) if has[k] and (k == 0 or not has[k - 1])]
                if on:
                    j = on[0]
            events.append((j, code, i))
    else:
        image = model_input(d["image_bgr"], side)
        first = gap_before > GAP_S
        action, capped = action_equivalent(d["cmd"], first, side)
        ball = d["ball"]
        ghost = (np.minimum(np.abs(ball[:, 0]), np.abs(0.42 - ball[:, 0])) < 0.004) & \
                (np.minimum(np.abs(ball[:, 1]), np.abs(0.32 - ball[:, 1])) < 0.004)
        valid = ((status & 1) > 0) & np.isfinite(ball).all(1) & ~ghost
        events = []
        seq_id = np.cumsum(first)
        bits = status & 30
        for i in range(n):  # first flag onset in each sequence ends it
            if bits[i] and (first[i] or not bits[i - 1]):
                if any(seq_id[e[0]] == seq_id[i] for e in events):
                    continue
                b = [bb for bb in (4, 2, 8, 16) if bits[i] & bb][0]
                events.append((i, BIT_TO_EVENT[b], i))
        # ball frozen >= 0.5 s at an end wall (probable unflagged goal): truncate the sequence there (no reward)
        step = np.r_[1.0, np.hypot(*np.diff(ball, axis=0).T)]
        i = 0
        while i < n:
            if step[i] < 5e-5 and not first[i]:
                j = i
                while j < n and step[j] < 5e-5 and not first[j]:
                    j += 1
                if t[j - 1] - t[i] >= 0.5 and min(ball[i, 0], 0.42 - ball[i, 0]) < 0.06:
                    k = j
                    while k < n and not first[k]:
                        k += 1
                    valid[i:k] = False
                    meta["frozen_truncations"] = meta.get("frozen_truncations", 0) + 1
                i = j
            else:
                i += 1
    # rows after a terminal (inside its sequence) are not part of the episode
    is_terminal = np.zeros(n, bool)
    reward = np.zeros(n, np.float32)
    opp_reward = np.zeros(n, np.float32)
    event = np.zeros(n, np.int8)
    for j, code, i_last in events:
        k = j + 1
        while k < n and not first[k]:
            valid[k] = False
            k += 1
        if valid[j]:
            is_terminal[j] = True
            reward[j], opp_reward[j] = EVENTS[code][0], EVENTS[code][1]
            event[j] = code
        else:
            meta["terminal_on_invalid_row"] = meta.get("terminal_on_invalid_row", 0) + 1
    segs = segments(valid, first, gap_before > GAP_S)
    # v2.1 stalls: the step after a player stall (its image ~65 ms old; the sim never does that) is removed WITHOUT
    # splitting the episode; the next kept row gets break_before, and the trainer never samples a window that spans
    # a break (agreed rule: no training window contains the stall step).
    stall = d["stall_before"].astype(bool) if (v2 and "stall_before" in keys) else np.zeros(n, bool)
    meta["stall_rows_removed"] = int((valid & stall).sum())
    kept = valid & ~stall
    is_first = np.zeros(n, bool); is_last = np.zeros(n, bool); episode = np.full(n, -1, np.int32)
    break_before = np.zeros(n, bool)
    for k, (a, b) in enumerate(segs):
        rows = np.flatnonzero(kept[a:b + 1]) + a
        if len(rows) == 0:
            continue
        is_first[rows[0]] = True; is_last[rows[-1]] = True; episode[rows] = k
        break_before[rows[1:]] = rows[1:] - rows[:-1] > 1
        is_terminal[a:b + 1] &= np.isin(np.arange(a, b + 1), rows[-1:])  # only the last kept row can be terminal
    if (stall & valid & (event > 0)).any():
        meta["terminal_on_stall_row"] = int((stall & valid & (event > 0)).sum())
    valid = kept
    is_terminal &= is_last
    reward[~is_terminal] = 0.0
    opp_reward[~is_terminal] = 0.0
    action = action.copy()
    action[is_last] = 0.0  # as the sim: the action stored on an episode's last row is masked
    ok = valid & (episode >= 0)
    meta.update({"rows": n, "valid_rows": int(ok.sum()), "segments": len(segs), "terminals": int(is_terminal.sum()),
                 "rewards": {str(v): int((reward == v).sum()) for v in (R, -R)},
                 "terminal_events": {str(c): int(((event == c) & is_terminal).sum()) for c in EVENTS},
                 "capped_step": float((capped[ok] & 1).mean()) if ok.any() else 0.0,
                 "capped_speed": float(((capped[ok] & 2) > 0).mean()) if ok.any() else 0.0,
                 "gaps_40_100ms_in_segments": int(((gap_before > 0.04) & (gap_before <= GAP_S) & ok & ~is_first).sum()),
                 "points": int(is_terminal.sum()),
                 "breaks": int((break_before & ok).sum()),
                 "minutes_valid": float(ok.sum() * 0.0203 / 60)})
    return {
        "format_version": np.str_(VERSION), "image": image.astype(np.uint8), "action": action.astype(np.float32),
        "action_capped": capped, "reward": reward, "opponent_reward": opp_reward, "is_first": is_first,
        "is_terminal": is_terminal, "is_last": is_last, "valid": ok, "episode": episode, "break_before": break_before & ok,
        "opponent_action": np.zeros((n, 2), np.float32), "t": t, "gap_before_s": gap_before.astype(np.float32),
        "event": event, "status": status.astype(np.int16), "meta": np.str_(json.dumps(meta)),
    }, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--side", default="left", choices=("left", "right"))
    ap.add_argument("--no-onset", action="store_true", help="v2: keep the terminal on the sequence's last step")
    ap.add_argument("--force-v1", action="store_true", help="ignore v2 fields (cross-check)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for p in args.inputs:
        out, meta = convert(p, args.side, not args.no_onset, args.force_v1)
        stem = os.path.basename(p).replace(".npz", "")
        dst = os.path.join(args.out_dir, stem + ".realft.npz")
        if os.path.exists(dst):
            sys.exit(f"{dst} exists; not overwriting (choose another out_dir)")
        np.savez_compressed(dst + ".part.npz", **out)
        os.replace(dst + ".part.npz", dst)
        meta["output"] = dst
        summary.append(meta)
        print(json.dumps(meta), flush=True)
    sp = os.path.join(args.out_dir, "convert_summary.json")
    old = json.load(open(sp)) if os.path.exists(sp) else []
    json.dump(old + summary, open(sp, "w"), indent=1)


if __name__ == "__main__":
    main()
