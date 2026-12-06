# realft episode format (version `realft-1.1`, 2026-11-01)

One file per rig game, `<name>.realft.npz` (numpy `savez_compressed`), written by `realft/convert_policy_steps.py`.
The trainer (`scripts/dreamer/realft_buffer.py`, config block `realft`) loads every `*.npz` in `realft.episodes_dir`
(several directories joined with `:`).

One row per **policy step** of the robot player (about 20 ms). Row `t` holds the observation the policy used at step
`t` and the action it chose after seeing it, exactly as the sim trainer stores a transition (the buffer pairs each
observation with the previous row's action when it samples).

| key | shape, dtype | meaning |
|---|---|---|
| `format_version` | str | `realft-1.1` (1.1 adds `break_before`; `realft-1` files load as files without breaks) |
| `image` | (N, 128, 128, 3) uint8 | the encoder input × 255, exactly as the player builds it: camera image `/board_image/downscaled` (96×126 BGR, board frame) → RGB → rot90 counter-clockwise (left player; clockwise for right) → zero pad at the bottom and right to 128×128. The sim's sprite render is the same 126×96 picture in the same corner. |
| `action` | (N, 2) float32 | the ego-frame action the policy chose after this row's image. If the input export has `action_raw` (the raw actor output, tanh mean, before any cap; logging player from 2026-11-02), that is used. Otherwise `action_eq` = swap(cmd)/1.2 (negated for the right player), which reproduces the published command and the rate limiter's state exactly. 0 on an episode's last row (the sim masks it too). `meta.action_source` says which. |
| `action_capped` | (N,) uint8 | 1: the 0.37 m/s step cap bound (the raw target lay further along the same ray); 2: the 1.2 m/s speed cap bound (raw norm ≥ 1, same direction). The command, and so the arm's motion, is identical either way. |
| `reward` | (N,) float32 | sim scale (term weight × 0.02 s): +20 robot scores (ball in the user goal), −20 user scores, −20 robot peg in its own goal while still on the magnet (export code 3), 0 user peg in its own goal (terminal; the sim's `opponent_in_goal` weight is 0). Non-zero only on terminal rows. |
| `opponent_reward` | (N,) float32 | the same events from the human's side (only used if real rows were mirrored, which they are not) |
| `is_first` | (N,) bool | first row of an episode (after a player reset: goal, pause, fault; or after a dropped stretch) |
| `is_terminal` | (N,) bool | a point ended the episode on this row: with export v2.1, `event_phys`, the first step whose image shows the sim's end condition (ball or peg centre within 19.05 mm of the goal centre); the camera's goal flag comes 0.24-0.39 s later. With v2: the flag's onset. |
| `is_last` | (N,) bool | last row of an episode (terminal or truncated) |
| `valid` | (N,) bool | row usable for training (rows outside episodes, and the step after a player stall, are kept in the file but not used) |
| `break_before` | (N,) bool | (1.1) a removed stall step lies between this row and the previous kept row of the same episode. The trainer restarts the RSSM there (`realft.stall_mode: split`, the default since 2026-11-01), so no window learns a transition across the stale-image gap; or, with `exclude`, it never samples a window that contains both rows. |
| `episode` | (N,) int32 | episode index in the file, −1 for invalid rows |
| `opponent_action` | (N, 2) float32 | zeros: the human's action is unknown (= the sim's opponent-dropout windows) |
| `t`, `gap_before_s` | (N,) | policy-step time (s) and time since the previous step |
| `event`, `status` | (N,) | event code on terminal rows (1 robot scores, 2 user scores, 3 robot peg in its own goal on the magnet, 4 user peg in its own goal) and camera status bits (1 ready, 2 ball in robot goal, 4 ball in user goal, 8 robot peg in its goal, 16 user peg in its goal) |
| `meta` | str (JSON) | source file, converter version, side, counts, consistency checks |

**Episodes (export v2.1, preferred).** The converter uses the export's RSSM-reset sequences (the player's own reset
log), its event table and its validity mask: ball visible and not the corner ghost; arm on, which ends when the peg
leaves the magnet (> 30 mm) until the next reset; not in the 0.5 s before a pause for a hand over the board.
- An episode is a run of valid rows inside one sequence without a gap over 0.1 s.
- **Terminals:** events 1-4 sit on `event_phys`, the step the sim would end on, and the rows after it are dropped.
  Code 3 is a robot own goal with the peg still on the magnet when it reached the goal (−20, terminal). Codes 5 (peg
  off the magnet) and 6 (own goal after the peg came off) are not terminals; the arm mask already removes their rows.
- **Stalls:** the step after a player stall (`stall_before`: no command for 2-4 periods, so a ~65 ms old image; the
  sim never does that) is invalid. The episode is not split; the next row gets `break_before`.
- With v2 (no `event_phys`), terminals go to the camera flag's onset.
- v1 (`export_steps.py`) still works with the converter's own rules, but cannot tell a peg that fell off the magnet
  from an own goal.

**Input the converter reads (rig `export_steps_v2.py` v2.1, per policy step):** `obs_image`, `image_bgr` (checked
against `obs_image`), `cmd`, `action_eq`, optional `action_raw` (the actor's tanh mean, ego frame, before scaling and
caps, when the logging player's record exists), `is_first`, `event`, `event_phys`, `events`, `stall_before`, `valid`,
`status`, `t`. A rig-side
one-command converter may also write this format directly: the keys and meanings in the table are the contract. The
trainer reads `image`, `action`, `reward`, `opponent_reward`, `is_first`, `is_terminal`, `is_last`, `valid`, `episode`
and `meta` (JSON with at least `source`).

**Data rule (rig protocol section 11, pre-registered):** g28 and g29 (the KL test set) and every serve-test bag are
never training data. The converter marks such files (`meta.excluded_source`). The trainer refuses any file whose path
or `meta.source` contains a string in `realft.exclude_sources` unless `realft.allow_excluded` is set, which only the
CPU plumbing test does.
- Folders: `rig_20261030_g27_v21` (g27, training-eligible); `rig_20261030_g28_g29_v21_DO_NOT_TRAIN` (format checks
  only); the superseded v2 folders `rig_20261030_g27_g29` (plumbing only) and `smoke_g27_only`.
- The rig's same-day tool `rig_tools/realft_round.sh <bag> <game_id>` writes
  `~/klask_play_bags/realft_work/<id>/<id>_policy_steps_v21.npz` and refuses test-set and serve-test bags. Convert that
  file with this converter.

**Not in the file, made by the trainer.** `opponent_image` = rot180 of the unpadded 126×96 image, padded again (exactly
how the sim renders the opponent's view); state vectors `policy`/`opponent` (not read by the image encoder) = 0;
`event`, `opp_phase`, stored latents = 0; every real window starts from the zero RSSM state with `is_first` set.

**g27-g29 (2026-10-30), export v2.1, converted 2026-11-01.**

| game | valid rows | episodes | stall steps removed | terminals: robot scores / user scores / robot own goal / user own goal |
|---|---:|---:|---:|---|
| g27 (training-eligible) | 8,177 (2.8 min) | 13 | 57 | 4 / 2 / 1 / 2 (rewards +20 × 4, −20 × 3, 0 × 2) |
| g28 (test set) | 11,475 | 8 | 103 | 1 / 1 / 1 / 0 |
| g29 (test set) | 8,483 | 9 | 47 | 2 / 0 / 1 / 0 |

**Stall handling (decided 2026-11-01): `realft.stall_mode: split` is the default.** Each break restarts the RSSM, and
every row stays usable.
- g27 under split: 7,359 train rows in 57 RSSM sequences (10 episodes + 47 stall restarts); all 7,295 window starts
  are allowed; 336 goal-anchored starts. The held-out part has 818 rows, 14 sequences, 3 terminals and 69 anchored
  starts.
- `exclude` stays available. It would drop 35-48% of window starts (g27 train: 4,309 of 7,295) and leave 1-19% of
  rows (g27: 9.9%) in no window.

The older v2 conversions (`rig_20261030_g27_g29`, `smoke_g27_only`) are superseded and kept for reference only.
