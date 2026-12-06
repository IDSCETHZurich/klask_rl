"""Biscuits: the three magnetic obstacle pieces of KLASK in the sim (built 2026-11-18; OFF unless env.biscuits.enable).

Model (2D, on the board, every physics step of 1 ms, all envs and biscuits batched; pure torch, no PhysX bodies):
  * A biscuit is a disc (radius 4.55 mm, mass 0.7 g) with a mode: FREE, STUCK to peg 1, STUCK to peg 2, or OUT (off the
    board or in a goal hole: out of play until the point ends).
  * FREE: pulled toward each peg centre by F(d) = A / (d^2 + h^2)^(n/2) (d centre to centre, clamped at contact; A set so
    that F(d_static) = mu_s m g: a resting biscuit starts to move at d_static = 45.8 mm, P2 staircases), Coulomb board
    friction (static mu_s, kinetic mu_k), a weaker biscuit-biscuit pull (bench: they jump together at ~15 mm), and
    impulse collisions with the pegs (kinematic), the walls, the other biscuits and the ball (two-body impulse with the
    ball's real PhysX mass; the ball gets the opposite impulse as a force for one physics step, so momentum is kept).
  * Capture: at peg contact (centre distance <= 12.0 mm) the biscuit sticks if, after the bounce, its kinetic energy
    relative to the peg is below the work it needs to climb out to d_static (magnet + kinetic friction); otherwise it
    bounces off (a fast fly-by can throw it away, as at 1.2 m/s in P3). A FREE biscuit that touches a STUCK one sticks to
    that biscuit's peg by the same test with the biscuit-biscuit pull (chain capture).
  * STUCK: carried on the peg rim at its angle theta. While the peg moves, theta swings toward the leading side of the
    motion, d(theta - phi)/ds = -k_lead sin(theta - phi - psi_eq), s = path length, psi_eq a small per-capture offset
    (P1 sweeps: the stuck biscuit reaches the new front ~60 mm after a reversal, median offset 28 deg). Released by a
    hard move only when the outward pseudo-acceleration -a_peg . n exceeds what the magnet holds at contact,
    F(contact) / m (P4: one stuck biscuit never fell at 21-26 m/s^2). A stuck biscuit sits up on the peg: NO ball
    contact. It is kept inside the walls by sliding round the rim.
  * OUT: a free biscuit whose centre is over a goal hole drops in; a hard wall hit throws it over the wall with a chance
    p(v_n); a hard ball hit makes it hop with a chance p(v), and a hopping biscuit that reaches a wall leaves the board.
    All these chances are guesses (no off-board event was identified in the bags).
  * Rule: >= n_stuck (2) on one peg ends the point (terminal): that seat loses, the other wins, by default the size of a
    goal. First event wins: a goal in the same env step counts only if the ball entered the hole circle at an earlier
    physics step than the second capture (ties: the goal).
  * Episodes: a fraction of the games have biscuits (drawn at every reset with the module's own random generator, so
    the env's other random streams are untouched). Games without biscuits behave exactly as with the switch off.
  * 2026-11-19 (v4): ``fraction_schedule: [[step_a, frac_a], [step_b, frac_b], ...]`` (default None = the fixed
    ``fraction``): the share at the trainer's env step, linear between the points and clamped outside them. The
    trainer sets ``env.biscuit_step_fn`` (a callable returning its step); every reset reads it before the per-game
    draw ``u < fraction`` (the same random numbers are drawn either way).
"""

from __future__ import annotations

import math

import torch

FREE, STUCK1, STUCK2, OUT = 0, 1, 2, 3
G = 9.81
BALL_Z = 0.032

DEFAULTS = {
    "enable": False,
    "fraction": 0.5,  # share of games with biscuits (drawn per game)
    "fraction_schedule": None,  # 2026-11-19 (v4): [[step, share], ...] linear in the env step, clamped; None = fraction
    "radius": 0.00455,  # 9.1 mm diameter (bench, 11-17)
    "mass": 0.0007,  # 0.7 g (measured)
    "peg_contact": 0.0120,  # biscuit centre to peg centre at contact (peg base 14.9 mm + biscuit radius)
    "ball_radius": 0.007,
    "marks_x": [-0.084, 0.0, 0.085],  # midline marks (env frame x; measured in the board background image)
    "marks_y": 0.0,
    "reset_sd": 0.002,  # hand-reset spread per axis (P1: biscuits 1.1-4.5 mm from the drawn mark)
    "reset_clip": 0.005,
    # fitted 2026-11-18 (SIM_MODEL.md, "v2"): a weak, nearly flat far field (n 4, h 35 mm) plus a steep near field
    # (1500 m/s^2 at contact, ~d^-10). P2 static jump 45.8 mm exact; P3 fly-by reach 36 / 22-24 / 18 mm at 0.3 / 0.6 /
    # 1.2 m/s, all 8 rig catches caught, rig misses not caught; near misses move 4-90 mm (rig 3.5-67; the v1 law
    # n 4, h 4 mm, mu_s 0.10 flung them up to 300 mm). Hold at contact ~1500 m/s^2 (P4: no fall at 21-26 m/s^2).
    # jump-time fix (2026-11-18, SIM_MODEL.md "Jump-time fix"): h 50 mm with mu_s 0.15 and the peg-motion dither below
    # (the rig's onset at fly-by speed is 50-54 mm, farther than the static 45 mm; old sim 32-37 mm, jumps 2x too fast).
    "magnet": {"d_static": 0.0458, "n": 4.0, "h": 0.05, "cutoff": 0.15, "near_accel": 1500.0, "near_k": 10.0},
    "bb_magnet": {"d_static": 0.015, "n": 4.0, "h": 0.0},
    # mu_k: the sliding deceleration below 0.45 m/s (the capture / near-miss fit). decel_table (refit 2026-11-18 from
    # 613 rig samples of biscuits sliding after ball hits, away from walls): deceleration [m/s^2] vs speed, linear in
    # between; rig 0.26 / 0.73 / 1.34 / 1.18 m/s^2 at <0.3 / 0.3-0.6 / 0.6-1.0 / >1.0 m/s. None: constant mu_k g.
    # dither_v: a moving peg lowers the static friction of a free biscuit toward kinetic, mu_s_eff = mu_k + (mu_s - mu_k)
    # exp(-v / dither_v), v the speed of its nearest peg (dither_tangential: only the speed across the line to it).
    # Peg at rest: mu_s, so the static jump distance stays 45.8 mm. None: off (the physics before the fix).
    "friction": {"mu_s": 0.15, "mu_k": 0.06, "dither_v": 0.1, "dither_tangential": False,
                 "decel_table": {"speeds": [0.0, 0.45, 0.8, 3.0], "decel": [0.5886, 0.5886, 1.3, 1.25]}},
    # refit 2026-11-18 (SIM_MODEL.md, part A2): ball 0.60 and contact friction 0.20, fitted jointly on 43 rig hits
    # (hand_01 with the ball found in the images 23, the human games 20; 90% e 0.51-0.69; the old 0.1 came from a speed
    # estimate that straddled the rest frames); wall 0.31 from 50 rig wall bounces; peg and biscuit-biscuit: guesses.
    "restitution": {"peg": 0.4, "ball": 0.60, "wall": 0.31, "biscuit": 0.4},
    "ball_friction": 0.20,
    "peg_friction": 0.3,  # Coulomb friction of the peg-biscuit impulse (tangential)
    # hold_accel: a stuck biscuit comes off when the outward pseudo-acceleration exceeds it (m/s^2). None: the pull law
    # at contact, F(contact) / m (x hold_scale). P4: one stuck biscuit never fell at 21-26 m/s^2 (a lower bound).
    "stuck": {"k_lead": 40.0, "psi_sd_deg": 40.0, "min_speed": 0.05, "hold_scale": 1.0, "hold_accel": None,
              "acc_tau": 0.005, "p_release_wall": 0.0},
    "walls": {"x": 0.16, "y_pos": 0.2151, "y_neg": 0.2089},  # measured wall faces (sim_fidelity.py header)
    "holes": {"y": None, "radius": 0.016},  # y None: env.goal_hole_y (or 0.17)
    # off the board (refit 2026-11-18): per wall impact with normal speed v_n, p = p_wall_max / (1 + exp(-(v_n -
    # wall_v50) / wall_scale)); rig: 0 of 48 impacts below 1.5 m/s left, 1 of 2 at 1.5-2.0, 6 of 7 above 2.0 (57 impacts,
    # 7 verified fly-offs, hand_01 and the human games). The old hop rule (p_hop_max > 0) is off; wall_v50 None = the old
    # linear ramp p_wall_max x clip((v_n - v_wall0) / (v_wall1 - v_wall0)).
    "out": {"p_hop_max": 0.0, "v_hop0": 0.8, "v_hop1": 2.0, "hop_vz_frac": 0.3,
            "p_wall_max": 1.0, "v_wall0": 0.8, "v_wall1": 2.3, "wall_v50": 2.0, "wall_scale": 0.25},
    "rule": {"enable": True, "n_stuck": 2, "point_reward": "goal"},
    "sprite_dir": None,  # None: <env sprite_dir>/biscuit (next to ball/ and peg/)
    "seed_offset": 7919,
    # per-episode domain randomization (2026-11-18; randomized a bit and on the
    # conservative side, otherwise they stick on the real table). Drawn per env at every reset from its own generator, skewed to the
    # SAFE side: a sim biscuit is never less sticky / harder to capture than the fit, often a bit more.
    #   pull_ratio: pull / friction, which sets the static start distance: 1.0 = the fitted 45.8 mm, 1.3 = ~52 mm;
    #   friction: factor on mu_s, mu_k and the sliding-decel table (the slide fit's uncertainty ~ +-10 %; at 0.8 with
    #     the fit's pull a fast fly-by biscuit arrives quicker and bounces off: 0.3 m/s reach 34 < 36 mm), drawn
    #     at least 1 / pull_ratio, so the pull (= pull_ratio x friction, also on the stuck hold and the capture
    #     energy) is never weaker than the fit's; the capture energy never falls below the fit's;
    #   dither_v: factor (smaller = the moving-peg loosening sets in earlier = stickier; capped a little above 1 since
    #     the fit is flat below 0.1 m/s and larger values move the fly-by onset further below the rig's);
    #   ball_restitution: the 90 % range of the 43-hit fit; mass [kg]: ball hits only (0.7 g weighed);
    #   wall_v50 [m/s]: the off-board 50 % speed (rig: 1 of 2 left at 1.5-2.0, 6 of 7 above 2.0).
    "dr": {"enable": False, "pull_ratio": [1.0, 1.3], "friction": [0.9, 1.1], "dither_v": [0.5, 1.2],
           "ball_restitution": [0.51, 0.69], "mass": [0.0006, 0.0008], "wall_v50": [1.8, 2.2]},
}


def merged_cfg(user: dict | None) -> dict:
    """DEFAULTS updated (one level deep for the nested blocks) with the user's env.biscuits block."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def parse_fraction_schedule(raw):
    """[[step, share], ...] -> [(int step, float share), ...]: >= 1 point, steps strictly increasing, shares in [0, 1].
    None stays None (the fixed fraction)."""
    if raw is None:
        return None
    try:
        pts = [(int(float(a)), float(b)) for a, b in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"biscuits: fraction_schedule must be [[step, share], ...], got {raw!r}") from exc
    if not pts:
        raise ValueError("biscuits: fraction_schedule needs at least one [step, share] point")
    if any(b <= a for (a, _), (b, _) in zip(pts, pts[1:])):
        raise ValueError(f"biscuits: fraction_schedule steps must increase strictly, got {raw!r}")
    if any(not (0.0 <= f <= 1.0) for _, f in pts):
        raise ValueError(f"biscuits: fraction_schedule shares must lie in [0, 1], got {raw!r}")
    return pts


def fraction_at(schedule, step) -> float:
    """The scheduled share at ``step``: linear between the points, the first / last share outside them."""
    s0, f0 = schedule[0]
    if step <= s0:
        return f0
    for (sa, fa), (sb, fb) in zip(schedule, schedule[1:]):
        if step <= sb:
            return fa + (fb - fa) * (step - sa) / (sb - sa)
    return schedule[-1][1]


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class MagnetLaw:
    """F(d) = F_far(d) + F_near(d) for d >= d_min, with F(d_static) = f_static exactly.

    far:  (f_static - F_near(d_static)) * ((d_static^2 + h^2) / (d^2 + h^2))^(n/2)
    near (optional, near_accel None = off): m * near_accel * (d_min / d)^near_k, a steep short-range term (its value at
    d_static is negligible for large near_k); m = mass_for_near."""

    def __init__(self, d_static, n, h, f_static, d_min, near_accel=None, near_k=8.0, mass_for_near=0.0):
        self.n, self.h2, self.d_min = float(n), float(h) ** 2, float(d_min)
        self.d_static = float(d_static)
        self.near = None if near_accel is None else (float(mass_for_near) * float(near_accel), float(near_k))
        f_near_s = self._near_f(self.d_static)
        self.A = (float(f_static) - f_near_s) * (self.d_static ** 2 + self.h2) ** (self.n / 2)
        if self.A <= 0:
            raise ValueError("biscuits: the near-field term alone exceeds the static force at d_static")

    def _near_f(self, d: float) -> float:
        if self.near is None:
            return 0.0
        return self.near[0] * (self.d_min / max(d, self.d_min)) ** self.near[1]

    def force(self, d):
        d = d.clamp(min=self.d_min)
        f = self.A * (d * d + self.h2) ** (-self.n / 2)
        if self.near is not None:
            f = f + self.near[0] * (self.d_min / d) ** self.near[1]
        return f

    def force_f(self, d: float) -> float:
        d = max(d, self.d_min)
        return self.A * (d * d + self.h2) ** (-self.n / 2) + self._near_f(d)

    def work(self, d0: float, d1: float, steps: int = 4000) -> float:
        """Integral of F from d0 to d1 (trapezoid)."""
        xs = torch.linspace(d0, d1, steps, dtype=torch.float64)
        f = self.A * (xs * xs + self.h2) ** (-self.n / 2)
        if self.near is not None:
            f = f + self.near[0] * (self.d_min / xs) ** self.near[1]
        return float(torch.trapezoid(f, xs))


class BiscuitCore:
    """Batched biscuit physics for N envs x 3 biscuits, independent of Isaac (pegs and ball come in as tensors)."""

    def __init__(self, cfg: dict, num_envs: int, device, hole_y: float = 0.17, seed: int = 0):
        c = merged_cfg(cfg)
        self.cfg = c
        self.N, self.K = int(num_envs), len(c["marks_x"])
        self.dev = torch.device(device)
        dev = self.dev
        self.r = float(c["radius"])
        self.m = float(c["mass"])
        self.rc = float(c["peg_contact"])
        self.rbb = 2 * self.r
        self.rball = float(c["ball_radius"]) + self.r
        fr = c["friction"]
        self.mu_s, self.mu_k = float(fr["mu_s"]), float(fr["mu_k"])
        # peg-motion dither (optional): a moving peg shakes the board / turns the field, so the static friction of a
        # free biscuit falls toward kinetic with the speed v of its nearest peg: mu_s_eff = mu_k + (mu_s - mu_k)
        # exp(-v / dither_v). Peg at rest: mu_s (static jump distance d_static unchanged). None: off.
        self.dither_v = fr.get("dither_v")
        self.dither_tangential = bool(fr.get("dither_tangential", False))
        # Stribeck friction (optional): mu(v) = mu_k + (mu_s - mu_k) exp(-|v| / v_stribeck); a biscuit just past the
        # static threshold creeps before it snaps (P1: 0.5-2 mm for 0.1-0.2 s). None: constant mu_k while sliding.
        vs = fr.get("v_stribeck")
        self.v_str = None if vs is None else float(vs)
        mg = c["magnet"]
        # load coupling (optional): the magnet also pulls the biscuit down onto the board, normal force
        # m g + kappa |F_pull|, so friction grows with the pull. The static jump distance stays d_static exactly:
        # F(d_static) = mu_s m g / (1 - mu_s kappa).
        self.kappa = float(fr.get("load_coupling", 0.0) or 0.0)
        if self.mu_s * self.kappa >= 1.0:
            raise ValueError("biscuits: friction.mu_s * friction.load_coupling must be < 1")
        self.law = MagnetLaw(mg["d_static"], mg["n"], mg["h"], self.mu_s * self.m * G / (1.0 - self.mu_s * self.kappa), self.rc,
                             near_accel=mg.get("near_accel"), near_k=mg.get("near_k", 8.0), mass_for_near=self.m)
        self.cutoff = float(mg.get("cutoff", 0.15))
        bb = c["bb_magnet"]
        self.law_bb = MagnetLaw(bb["d_static"], bb["n"], bb["h"], self.mu_s * self.m * G, self.rbb)
        # capture energy per unit mass: climb from contact out to d_static against the pull plus kinetic friction
        self.e_capture = (self.law.work(self.rc, self.law.d_static) * (1.0 - self.mu_k * self.kappa) / self.m
                          + self.mu_k * G * (self.law.d_static - self.rc))
        self.e_capture_bb = (self.law_bb.work(self.rbb, self.law_bb.d_static) / self.m
                             + self.mu_k * G * max(self.law_bb.d_static - self.rbb, 0.0))
        rs = c["restitution"]
        self.e_peg, self.e_ball, self.e_wall, self.e_bb = (float(rs["peg"]), float(rs["ball"]), float(rs["wall"]),
                                                           float(rs["biscuit"]))
        self.mu_pb = float(c["peg_friction"])
        self.mu_ball = float(c.get("ball_friction", 0.0) or 0.0)
        dtab = fr.get("decel_table")
        if dtab is not None:
            self._dt_s = torch.tensor([float(x) for x in dtab["speeds"]], device=dev)
            self._dt_d = torch.tensor([float(x) for x in dtab["decel"]], device=dev)
            if self._dt_s.numel() < 2 or not bool((self._dt_s[1:] > self._dt_s[:-1]).all()):
                raise ValueError("biscuits: friction.decel_table.speeds must be >= 2 increasing values")
        self.dtab = dtab is not None
        st = c["stuck"]
        self.k_lead, self.psi_sd = float(st["k_lead"]), math.radians(float(st["psi_sd_deg"]))
        self.min_speed, self.acc_tau = float(st["min_speed"]), float(st["acc_tau"])
        ha = st.get("hold_accel")
        self.a_hold = float(ha) if ha is not None else float(st["hold_scale"]) * self.law.force_f(self.rc) / self.m
        self.p_release_wall = float(st["p_release_wall"])
        self.theta_min = 2 * math.asin(min(1.0, self.r / self.rc))  # two biscuits side by side on the rim
        w = c["walls"]
        self.x_lim = float(w["x"]) - self.r
        self.y_hi, self.y_lo = float(w["y_pos"]) - self.r, -float(w["y_neg"]) + self.r
        hy = c["holes"]["y"]
        hy = float(hole_y) if hy is None else float(hy)
        self.holes = torch.tensor([[0.0, -hy], [0.0, hy]], device=dev)
        self.r_hole = float(c["holes"]["radius"])
        o = c["out"]
        self.out = {k: (None if v is None else float(v)) for k, v in o.items()}
        self.marks = torch.tensor([[float(x), float(c["marks_y"])] for x in c["marks_x"]], device=dev)
        self.reset_sd, self.reset_clip = float(c["reset_sd"]), float(c["reset_clip"])
        self.fraction = float(c["fraction"])
        # 2026-11-19 (v4): scheduled share (None = the fixed fraction above). Until the first set_step: the first point.
        self.fraction_schedule = parse_fraction_schedule(c.get("fraction_schedule"))
        if self.fraction_schedule is not None:
            self.fraction = self.fraction_schedule[0][1]
            self.schedule_step = None
            self.games_drawn = 0  # resets drawn since the start (games), and how many got biscuits (a device tensor)
            self.games_active = torch.zeros((), dtype=torch.long, device=dev)
        rule = c["rule"]
        self.rule_on, self.n_rule = bool(rule.get("enable", True)), int(rule.get("n_stuck", 2))
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed) + int(c["seed_offset"]))
        N, K = self.N, self.K
        z = lambda *s: torch.zeros(*s, device=dev)
        self.p = z(N, K, 2)
        self.v = z(N, K, 2)
        self.mode = torch.full((N, K), OUT, dtype=torch.long, device=dev)
        self.moving = torch.zeros(N, K, dtype=torch.bool, device=dev)
        self.theta = z(N, K)
        self.psi_eq = z(N, K)
        self.air = z(N, K)
        self.active = torch.zeros(N, dtype=torch.bool, device=dev)
        self.peg_acc = z(N, 2, 2)
        self.prev_peg_v = z(N, 2, 2)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.step_idx = 0  # physics steps since start
        self.rule_step = torch.full((N, 2), -1, dtype=torch.long, device=dev)  # step a peg first held >= n_rule
        # per-env event counters for the current game (reset with the game) and totals (never reset)
        self.ev_names = ("capture", "chain", "release_move", "release_wall", "ball_hit", "wall_hit", "hop",
                         "out_wall", "out_hole", "bounce_peg")
        self.ev = torch.zeros(N, len(self.ev_names), dtype=torch.long, device=dev)  # this game
        self.ev_total = torch.zeros(N, len(self.ev_names), dtype=torch.long, device=dev)  # since the start
        self._eye = torch.eye(self.K, dtype=torch.bool, device=dev)[None]
        self._lo = torch.tensor([-self.x_lim, self.y_lo], device=dev)
        self._hi = torch.tensor([self.x_lim, self.y_hi], device=dev)
        self.f_s, self.f_k = self.mu_s * self.m * G, self.mu_k * self.m * G
        idx = torch.arange(N * K * 3, device=dev, dtype=torch.long).reshape(N, K, 3)
        self._hash_base = idx * 0x632BE59BD9B4E019 + (int(seed) * 1000003 + 12345)
        # env.biscuits.dr: per-env factors, redrawn at every reset (own generator: the fraction draw, the reset spread
        # and the hash RNG are untouched). Off: none of this exists and the step is the code path above, unchanged.
        drc = c.get("dr") or {}
        self.dr_on = bool(drc.get("enable", False))
        if self.dr_on:
            keys = ("pull_ratio", "friction", "dither_v", "ball_restitution", "mass", "wall_v50")
            self.dr_rng = {k: (float(drc[k][0]), float(drc[k][1])) for k in keys}
            for k, (lo, hi) in self.dr_rng.items():
                if not (0.0 < lo <= hi):
                    raise ValueError(f"biscuits: dr.{k} must be [lo, hi] with 0 < lo <= hi")
            self.dr_gen = torch.Generator(device=dev)
            self.dr_gen.manual_seed(int(seed) + int(c["seed_offset"]) + 104729)
            self.dr_fric = torch.ones(N, device=dev)
            self.dr_pull = torch.ones(N, device=dev)
            self.dr_dv = torch.ones(N, device=dev)
            self.dr_e = torch.full((N,), self.e_ball, device=dev)
            self.dr_m = torch.full((N,), self.m, device=dev)
            self.dr_v50 = torch.full((N,), float(o.get("wall_v50") or 0.0), device=dev)
            # the capture energy in its two parts: the pull's work (x pull) and the kinetic friction (x friction)
            self._ecap_pull = self.law.work(self.rc, self.law.d_static) * (1.0 - self.mu_k * self.kappa) / self.m
            self._ecap_fric = self.mu_k * G * (self.law.d_static - self.rc)

    # ------------------------------------------------------------------------------------------------------------
    def set_step(self, step) -> None:
        """2026-11-19 (v4): with fraction_schedule, the share for the next draws = the schedule at this env step."""
        if self.fraction_schedule is None:
            return
        self.schedule_step = int(step)
        self.fraction = fraction_at(self.fraction_schedule, self.schedule_step)

    def reset(self, env_ids, peg_v=None):
        """Biscuits of env_ids back on their marks (hand-reset spread), all FREE at rest; draw whether the game has any."""
        ids = torch.as_tensor(env_ids, device=self.dev, dtype=torch.long)
        n = ids.numel()
        if n == 0:
            return
        u = torch.rand(n, generator=self.gen, device=self.dev)
        act = u < self.fraction
        if self.fraction_schedule is not None:  # 2026-11-19 (v4): realised share (logged by the trainer)
            self.games_drawn += n
            self.games_active += act.sum()
        jit = (torch.randn(n, self.K, 2, generator=self.gen, device=self.dev) * self.reset_sd).clamp(-self.reset_clip, self.reset_clip)
        psi = torch.randn(n, self.K, generator=self.gen, device=self.dev) * self.psi_sd
        self.active[ids] = act
        self.p[ids] = self.marks[None] + jit
        self.v[ids] = 0.0
        self.mode[ids] = torch.where(act[:, None], torch.full_like(self.mode[ids], FREE), torch.full_like(self.mode[ids], OUT))
        self.moving[ids] = False
        self.theta[ids] = 0.0
        self.psi_eq[ids] = psi.clamp(-math.pi / 2, math.pi / 2)
        self.air[ids] = 0.0
        self.peg_acc[ids] = 0.0
        self.fresh[ids] = True
        self.rule_step[ids] = -1
        self.ev[ids] = 0
        if self.dr_on:
            U = torch.rand(n, 6, generator=self.dr_gen, device=self.dev)
            lerp = lambda k, x: self.dr_rng[k][0] + x * (self.dr_rng[k][1] - self.dr_rng[k][0])
            ratio = lerp("pull_ratio", U[:, 0])  # start distance >= the fit's when >= 1
            flo = (1.0 / ratio).clamp(min=self.dr_rng["friction"][0])  # pull = ratio x friction >= the fit's pull
            fr = flo + U[:, 1] * (self.dr_rng["friction"][1] - flo).clamp(min=0.0)
            self.dr_fric[ids] = fr
            self.dr_pull[ids] = ratio * fr
            self.dr_dv[ids] = lerp("dither_v", U[:, 2])
            self.dr_e[ids] = lerp("ball_restitution", U[:, 3])
            self.dr_m[ids] = lerp("mass", U[:, 4])
            self.dr_v50[ids] = lerp("wall_v50", U[:, 5])

    def stuck_counts(self):
        return torch.stack([(self.mode == STUCK1).sum(1), (self.mode == STUCK2).sum(1)], 1)

    # ------------------------------------------------------------------------------------------------------------
    def step(self, peg_p, peg_v, ball_p, ball_v, ball_m, ball_ok, dt: float):
        """One physics step. peg_p, peg_v: (N, 2, 2); ball_p, ball_v: (N, 2); ball_m: (N,); ball_ok: (N,) bool.
        Returns the impulse on the ball (N, 2) [N s]. Fully vectorised (pegs and biscuit pairs as tensor dims)."""
        self.step_idx += 1
        return self._step(peg_p, peg_v, ball_p, ball_v, ball_m, ball_ok, float(dt), self.step_idx)

    def _decel(self, sp):
        """friction.decel_table: deceleration at speed sp, linear between the table points, flat outside."""
        s, d = self._dt_s, self._dt_d
        i = torch.bucketize(sp.contiguous(), s[1:-1])
        s0, s1, d0, d1 = s[i], s[i + 1], d[i], d[i + 1]
        return d0 + ((sp - s0) / (s1 - s0)).clamp(0.0, 1.0) * (d1 - d0)

    def _uniform(self, step_idx: int):
        """(N, K, 3) uniforms from a counter-based hash (splitmix64) of (seed, step, env, biscuit, stream): no generator
        state, the env's other random streams are untouched, the same numbers on every device."""
        c = (int(step_idx) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = self._hash_base + (c - (1 << 64) if c >= (1 << 63) else c)
        z = x * -7046029254386353131
        z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
        z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
        z = z ^ ((z >> 31) & 0x1FFFFFFFF)
        return ((z >> 40) & 0xFFFFFF).float() * (1.0 / 16777216.0)

    def _step(self, peg_p, peg_v, ball_p, ball_v, ball_m, ball_ok, dt: float, step_idx: int):
        N, K = self.N, self.K
        eye = self._eye
        # peg acceleration (EMA), restarted at game starts
        a_raw = (peg_v - self.prev_peg_v) * (1.0 / dt) * (~self.fresh)[:, None, None]
        self.peg_acc = self.peg_acc + (a_raw - self.peg_acc) * min(1.0, dt / self.acc_tau)
        self.prev_peg_v = peg_v.clone()
        self.fresh = torch.zeros_like(self.fresh)
        u = self._uniform(step_idx)
        act = self.active[:, None]
        mode = self.mode
        # ---------------- stuck biscuits: ride on the rim ----------------
        st2 = (mode == STUCK2) & act
        stuck = ((mode == STUCK1) & act) | st2
        sel = st2[..., None]
        P = torch.where(sel, peg_p[:, 1:2], peg_p[:, 0:1])
        V = torch.where(sel, peg_v[:, 1:2], peg_v[:, 0:1])
        A = torch.where(sel, self.peg_acc[:, 1:2], self.peg_acc[:, 0:1])
        spd = V.norm(dim=-1)
        phi = torch.atan2(V[..., 1], V[..., 0])
        theta = self.theta - self.k_lead * dt * torch.sin(_wrap(self.theta - phi - self.psi_eq)) * spd * (spd > self.min_speed)
        dij = _wrap(theta[:, :, None] - theta[:, None, :])
        same = stuck[:, :, None] & stuck[:, None, :] & (mode[:, :, None] == mode[:, None, :]) & ~eye
        push = ((self.theta_min - dij.abs()).clamp(min=0.0) * 0.5 * torch.where(dij >= 0, 1.0, -1.0) * same).sum(-1)
        theta = theta + push
        cs = torch.stack([torch.cos(theta), torch.sin(theta)], -1)
        ps = P + self.rc * cs
        clamped = torch.maximum(torch.minimum(ps, self._hi), self._lo)
        at_wall = stuck & (clamped != ps).any(-1)
        theta = torch.where(at_wall, torch.atan2(clamped[..., 1] - P[..., 1], clamped[..., 0] - P[..., 0]), theta)
        cs = torch.stack([torch.cos(theta), torch.sin(theta)], -1)
        ps = torch.maximum(torch.minimum(P + self.rc * cs, self._hi), self._lo)
        a_out = -(A * cs).sum(-1)
        rel_move = stuck & (a_out > (self.a_hold * self.dr_pull[:, None] if self.dr_on else self.a_hold))
        rel_wall = at_wall & (u[..., 0] < self.p_release_wall)
        released = rel_move | rel_wall
        sm = stuck[..., None]
        p = torch.where(sm, ps, self.p)
        v = torch.where(sm, (ps - self.p) * (1.0 / dt), self.v)
        theta = torch.where(stuck, theta, self.theta)
        mode = torch.where(released, torch.zeros_like(mode), mode)
        stuck = stuck & ~released
        moving = self.moving | released
        # ---------------- free biscuits: forces, friction, integration ----------------
        free = act & (mode == FREE)
        inplay = act & (mode != OUT)
        dpeg = peg_p[:, None, :, :] - p[:, :, None, :]  # (N, K, 2, 2) biscuit -> peg
        dist = dpeg.norm(dim=-1).clamp(min=1e-6)
        fmag = self.law.force(dist) * (dist < self.cutoff) / dist
        if self.dr_on:
            fmag = fmag * self.dr_pull[:, None, None]
        F = (fmag[..., None] * dpeg).sum(2)
        dbb = p[:, None, :, :] - p[:, :, None, :]  # [n, i, j] = p_j - p_i
        dd = dbb.norm(dim=-1).clamp(min=1e-6)
        pair = inplay[:, None, :] & inplay[:, :, None] & ~eye & (dd < 0.05)
        F = F + ((self.law_bb.force(dd) * pair / dd)[..., None] * dbb).sum(2)
        tilt = getattr(self, "tilt", None)
        if tilt is not None:  # env.table_tilt (2026-11-18): a sliding biscuit feels the full in-plane gravity m g sin
            F = F + self.m * tilt[:, None, :]
        F = F * free[..., None]
        Fn = F.norm(dim=-1)
        if self.kappa > 0:  # normal force m g + kappa |F|: per-biscuit friction forces
            load = 1.0 + self.kappa * Fn / (self.m * G)
            f_s, f_k = self.f_s * load, self.f_k * load
        else:
            f_s, f_k = self.f_s, self.f_k
        if self.dr_on:
            f_s, f_k = f_s * self.dr_fric[:, None], f_k * self.dr_fric[:, None]
        if self.dither_v:
            ip = dist.argmin(-1, keepdim=True)  # nearest peg
            if self.dither_tangential:  # the peg's speed across the line to the biscuit: the field direction turns
                uh = dpeg / dist[..., None]
                vt = (peg_v[:, None, :, 0] * uh[..., 1] - peg_v[:, None, :, 1] * uh[..., 0]).abs()
            else:
                vt = peg_v.norm(dim=-1)[:, None, :].expand(N, K, 2)
            vnear = torch.gather(vt, 2, ip)[..., 0]
            dvel = float(self.dither_v) * self.dr_dv[:, None] if self.dr_on else float(self.dither_v)
            f_s = f_k + (f_s - f_k) * torch.exp(-vnear / dvel)
        moving = (moving | (Fn > f_s)) & free
        sp = v.norm(dim=-1)
        if self.dtab:  # measured speed-dependent sliding deceleration (x the load factor when coupled)
            f_k = self.m * self._decel(sp) * (load if self.kappa > 0 else 1.0)
            if self.dr_on:
                f_k = f_k * self.dr_fric[:, None]
        dirv = torch.where((sp > 1e-5)[..., None], v / sp.clamp(min=1e-9)[..., None], F / Fn.clamp(min=1e-12)[..., None])
        fk = f_k if self.v_str is None else f_k + (f_s - f_k) * torch.exp(-sp / self.v_str)
        fk = fk[..., None] if torch.is_tensor(fk) else fk
        v_new = v + (F - fk * dirv) * (dt / self.m)
        weak = Fn <= f_s
        stop = moving & weak & (((v_new * v).sum(-1) < 0) | (v_new.norm(dim=-1) < 1e-4))
        moving = moving & ~stop
        v = torch.where(free[..., None], v_new * moving[..., None], v)
        p = p + v * dt * free[..., None]
        air = (self.air - dt).clamp(min=0.0)
        # ---------------- (a) pegs (kinematic): bounce, then the capture test ----------------
        dlt = p[:, :, None, :] - peg_p[:, None, :, :]  # (N, K, 2, 2) peg -> biscuit
        dk = dlt.norm(dim=-1).clamp(min=1e-9)
        hit = free[..., None] & (dk < self.rc)
        nrm = dlt / dk[..., None]
        vrel = v[:, :, None, :] - peg_v[:, None, :, :]
        vn = (vrel * nrm).sum(-1)
        vt = vrel - vn[..., None] * nrm
        vtn = vt.norm(dim=-1)
        jn = (-vn).clamp(min=0.0) * (1 + self.e_peg)
        dvt = torch.minimum(self.mu_pb * jn, vtn)
        vrel2 = vrel + jn[..., None] * nrm - (dvt / vtn.clamp(min=1e-9))[..., None] * vt
        # DR: never below the fit's capture energy (a low friction draw would otherwise let fast biscuits bounce off)
        e_cap = ((self._ecap_pull * self.dr_pull + self._ecap_fric * self.dr_fric).clamp(min=self.e_capture)[:, None, None]
                 if self.dr_on else self.e_capture)
        cap = hit & (0.5 * (vrel2 * vrel2).sum(-1) < e_cap)
        h1 = hit[..., 1] & ~hit[..., 0]  # the second peg (a biscuit touches at most one)
        hit_any = hit.any(-1)
        pick = lambda x: torch.where(h1[..., None], x[:, :, 1], x[:, :, 0])
        nrm_h = pick(nrm)
        p = torch.where(hit_any[..., None], pick(peg_p[:, None, :, :] + nrm * self.rc), p)
        v = torch.where(hit_any[..., None], pick(peg_v[:, None, :, :] + vrel2), v)
        capk = torch.where(h1, cap[..., 1], cap[..., 0])
        ev_capture = capk
        ev_bounce = hit_any & ~capk & (torch.where(h1, vn[..., 1], vn[..., 0]) < 0)
        mode = torch.where(capk, torch.where(h1, torch.full_like(mode, STUCK2), torch.full_like(mode, STUCK1)), mode)
        theta = torch.where(capk, torch.atan2(nrm_h[..., 1], nrm_h[..., 0]), theta)
        moving = (moving | hit_any) & ~capk
        free = free & ~capk
        stuck = stuck | capk
        # ---------------- (b) chain capture, (c) free-free ----------------
        dlt = p[:, :, None, :] - p[:, None, :, :]  # [n, i, j] = p_i - p_j
        dij = dlt.norm(dim=-1).clamp(min=1e-9)
        nrm = dlt / dij[..., None]
        close = (dij < self.rbb) & ~eye
        vrel = v[:, :, None, :] - v[:, None, :, :]
        vn = (vrel * nrm).sum(-1)
        chain = close & free[:, :, None] & stuck[:, None, :]
        has_ch = chain.any(-1)
        js = chain.to(torch.float32).argmax(-1)  # (N, K) the stuck partner
        g2 = lambda x: torch.gather(x, 2, js[:, :, None, None].expand(N, K, 1, 2))[:, :, 0]
        jn = (-vn).clamp(min=0.0) * (1 + self.e_bb)
        vrel2 = vrel + jn[..., None] * nrm
        capc = chain & (0.5 * (vrel2 * vrel2).sum(-1) < self.e_capture_bb)
        capi = has_ch & torch.gather(capc, 2, js[:, :, None])[:, :, 0]
        pj = torch.gather(p, 1, js[..., None].expand(N, K, 2))
        vj = torch.gather(v, 1, js[..., None].expand(N, K, 2))
        mj = torch.gather(mode, 1, js)
        p_ch = pj + g2(nrm) * self.rbb
        p = torch.where(has_ch[..., None], p_ch, p)
        v = torch.where(has_ch[..., None], vj + g2(vrel2), v)
        Pm = torch.where((mj == STUCK2)[..., None], peg_p[:, 1:2], peg_p[:, 0:1])
        theta = torch.where(capi, torch.atan2(p_ch[..., 1] - Pm[..., 1], p_ch[..., 0] - Pm[..., 0]), theta)
        mode = torch.where(capi, mj, mode)
        free = free & ~capi
        stuck = stuck | capi
        moving = moving & ~capi
        ff = close & free[:, :, None] & free[:, None, :]
        jff = (-vn).clamp(min=0.0) * (0.5 * (1 + self.e_bb)) * ff
        v = v + (jff[..., None] * nrm).sum(2)
        p = p + (((self.rbb - dij).clamp(min=0.0) * 0.5 * ff)[..., None] * nrm).sum(2)
        moving = moving | ff.any(-1)
        # ---------------- (d) the ball (free biscuits only; stuck ones sit up on the peg) ----------------
        dlt = p - ball_p[:, None, :]
        db = dlt.norm(dim=-1).clamp(min=1e-9)
        nrm = dlt / db[..., None]
        vrel = v - ball_v[:, None, :]
        vn = (vrel * nrm).sum(-1)
        hitb = free & ball_ok[:, None] & (db < self.rball)
        appr = hitb & (vn < 0)
        mb = self.dr_m[:, None] if self.dr_on else self.m  # the biscuit's mass in the ball impulse
        e_b = self.dr_e[:, None] if self.dr_on else self.e_ball
        mred = 1.0 / (1.0 / mb + 1.0 / ball_m.clamp(min=1e-6)[:, None]) if self.dr_on else \
            1.0 / (1.0 / self.m + 1.0 / ball_m.clamp(min=1e-6))[:, None]
        jimp = (-(1 + e_b) * vn * mred) * appr  # N s along nrm
        vt = vrel - vn[..., None] * nrm
        vtn = vt.norm(dim=-1)
        jt = torch.minimum(self.mu_ball * jimp, mred * vtn) * appr  # Coulomb, at most stopping the sliding
        tdir = vt / vtn.clamp(min=1e-9)[..., None]
        imp = jimp[..., None] * nrm - jt[..., None] * tdir  # impulse on the biscuit; the ball gets the opposite
        if self.dr_on:
            v = v + imp * (1.0 / mb)[..., None]
            dv = imp.norm(dim=-1) * (1.0 / mb)
        else:
            v = v + imp * (1.0 / self.m)
            dv = imp.norm(dim=-1) * (1.0 / self.m)
        J_ball = -imp.sum(1)
        p = torch.where(hitb[..., None], ball_p[:, None, :] + nrm * self.rball, p)
        moving = moving | appr
        o = self.out
        ph = o["p_hop_max"] * ((dv - o["v_hop0"]) / max(o["v_hop1"] - o["v_hop0"], 1e-6)).clamp(0, 1)
        hop = appr & (u[..., 1] < ph)
        air = torch.where(hop, 2 * o["hop_vz_frac"] * dv / G, air)
        # ---------------- (e) walls ----------------
        fm = free[..., None]
        over_hi = fm & (p > self._hi)
        over_lo = fm & (p < self._lo)
        into = torch.where(over_hi, v.clamp(min=0.0), torch.where(over_lo, (-v).clamp(min=0.0), torch.zeros_like(v)))
        vin = into.max(-1).values
        v = torch.where((over_hi & (v > 0)) | (over_lo & (v < 0)), -self.e_wall * v, v)
        p = torch.where(fm, torch.maximum(torch.minimum(p, self._hi), self._lo), p)
        wall = free & (vin > 0)
        if o.get("wall_v50") is not None:
            v50 = self.dr_v50[:, None] if self.dr_on else o["wall_v50"]
            pw = o["p_wall_max"] * torch.sigmoid((vin - v50) / max(o["wall_scale"], 1e-6))
        else:
            pw = o["p_wall_max"] * ((vin - o["v_wall0"]) / max(o["v_wall1"] - o["v_wall0"], 1e-6)).clamp(0, 1)
        over = wall & ((air > 0) | (u[..., 2] < pw))
        # ---------------- (f) goal holes (a hopping biscuit flies over) ----------------
        dh = (p[:, :, None, :] - self.holes[None, None]).norm(dim=-1).min(-1).values
        inhole = free & ~over & (air <= 0) & (dh < self.r_hole)
        gone = over | inhole
        mode = torch.where(gone, torch.full_like(mode, OUT), mode)
        v = v * (~gone)[..., None]
        moving = moving & ~gone
        self.p, self.v, self.mode, self.moving, self.theta, self.air = p, v, mode, moving, theta, air
        ev = torch.stack([ev_capture, capi, rel_move, rel_wall, appr, wall, hop, over, inhole, ev_bounce], -1).sum(1)
        self.ev = self.ev + ev
        self.ev_total = self.ev_total + ev
        cnt = torch.stack([(mode == STUCK1).sum(1), (mode == STUCK2).sum(1)], 1)
        self.rule_step = torch.where((cnt >= self.n_rule) & (self.rule_step < 0), torch.full_like(self.rule_step, step_idx),
                                     self.rule_step)
        return J_ball

    # ------------------------------------------------------------------------------------------------------------
    def render_state(self):
        """(N, K, 2) positions and (N, K) visible mask (in play: free or stuck in an active game)."""
        vis = self.active[:, None] & (self.mode != OUT)
        return self.p, vis


# ======================================================================================================================
# Isaac Lab glue
# ======================================================================================================================


class BiscuitSim:
    """BiscuitCore inside the Isaac env: one core step per physics step, from a hook on the ball's write to PhysX (the
    articulation and the ball's state are those after the previous physics step); the ball's impulse is added to its
    external force for that step. Installed by the reset event ``reset_biscuits`` on the env's first reset (after
    ball_physics has installed its drag, whose write it wraps)."""

    def __init__(self, env, cfg: dict, hole_y: float):
        self.env = env
        seed = int(getattr(env.cfg, "seed", 0) or 0)
        self.core = BiscuitCore(cfg, env.num_envs, env.device, hole_y=hole_y, seed=seed)
        self.ball = env.scene["ball"]
        klask = env.scene["klask"]
        self.klask = klask
        self.peg_ids = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
        self.dt = float(env.physics_dt)
        self._last_counter = None
        self.goal_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)  # ball first in a hole circle
        self._goal_r = None
        self._goal_c = None
        self._force = torch.zeros(env.num_envs, 2, device=env.device)
        self.log = None  # set to a list to record per-physics-step states (tests, videos)
        drag = getattr(env, "ball_drag", None)
        if drag is not None:
            self._inner = drag._orig_write
            drag._orig_write = self._write_with_drag
            self._mode = "drag"
        else:
            self._inner = self.ball.write_data_to_sim
            self.ball.write_data_to_sim = self._write_alone
            self._mode = "alone"
        env.biscuit_sim = self

    def set_goal_circles(self, centres, radius, max_vel):
        self._goal_c = torch.tensor(centres, dtype=torch.float32, device=self.env.device)
        self._goal_r, self._goal_vmax = float(radius), float(max_vel)

    def _physics_step(self):
        env = self.env
        counter = int(getattr(env, "_sim_step_counter", 0))
        if counter == self._last_counter:
            return False
        self._last_counter = counter
        org = env.scene.env_origins
        peg_p = self.klask.data.body_pos_w[:, self.peg_ids, 0:2] - org[:, None, 0:2]
        peg_v = self.klask.data.body_lin_vel_w[:, self.peg_ids, 0:2]
        bpos = self.ball.data.root_pos_w - org
        bvel = self.ball.data.root_lin_vel_w
        ok = (bpos[:, 2] - BALL_Z).abs() < 0.004
        if not hasattr(self, "_mass"):
            self.refresh_mass()
        self.core.tilt = getattr(env, "table_tilt_acc", None)  # env.table_tilt (table_tilt.py): in-plane gravity
        J = self.core.step(peg_p, peg_v, bpos[:, 0:2], bvel[:, 0:2], self._mass, ok, self.dt)
        self._force = J / self.dt
        # 2026-11-18 (new recipe): with the fitted goal model in mode rule (goal_model.py) the goal event is its capture,
        # latched per env until the reset. The ball's write hooks run BallDrag -> this -> GoalModel, so a capture seen
        # here happened in the previous physics step (_resolve adds one made in this env step's last physics step).
        gm = getattr(env, "goal_model", None)
        if gm is not None and gm.rule:
            cap = gm.captured.any(-1)
            self.goal_step = torch.where(cap & (self.goal_step < 0), torch.full_like(self.goal_step, self.core.step_idx - 1),
                                         self.goal_step)
        # ball in a hole circle (the goal terms' test) at this physics step: the first step of the current env step
        elif self._goal_c is not None:
            dgo = (bpos[:, None, 0:2] - self._goal_c[None]).norm(dim=-1).min(-1).values
            ing = (dgo <= self._goal_r) & (bvel[:, 0:2].norm(dim=-1) <= self._goal_vmax)
            self.goal_step = torch.where(ing & (self.goal_step < 0), torch.full_like(self.goal_step, self.core.step_idx),
                                         torch.where(ing, self.goal_step, torch.full_like(self.goal_step, -1)))
        if self.log is not None:
            self.log.append({"t": counter, "p": self.core.p.clone(), "mode": self.core.mode.clone(),
                             "peg": peg_p.clone(), "ball": bpos[:, 0:2].clone(), "theta": self.core.theta.clone(),
                             "ball_v": bvel[:, 0:2].clone(), "v": self.core.v.clone()})
        return True

    def refresh_mass(self):
        self._mass = self.ball.root_physx_view.get_masses().reshape(-1).to(self.env.device).float()

    def _write_with_drag(self):
        self._physics_step()
        b = self.ball
        b._external_force_b[:, 0, 0:2] += self._force
        b.has_external_wrench = True
        self._inner()

    def _write_alone(self):
        self._physics_step()
        b = self.ball
        b._external_force_b[:, 0, 0:2] = self._force
        b._external_force_b[:, 0, 2] = 0.0
        b._external_torque_b[:] = 0.0
        b._use_global_wrench_frame = True
        b.has_external_wrench = True
        self._inner()


def reset_biscuits(env, env_ids, cfg: dict, hole_y: float, goal_centres=None, goal_radius=0.01905, goal_max_vel=5.0):
    """Reset event (mode "reset", last in the events): installs the BiscuitSim on the first call, then puts the
    biscuits of env_ids back on their marks and draws whether each game has biscuits."""
    sim = getattr(env, "biscuit_sim", None)
    if sim is None:
        sim = BiscuitSim(env, cfg, hole_y)
        if goal_centres is not None:
            sim.set_goal_circles(goal_centres, goal_radius, goal_max_vel)
    if sim.core.fraction_schedule is not None:  # 2026-11-19 (v4): the share at the trainer's step (bound by the trainer)
        step_fn = getattr(env, "biscuit_step_fn", None)
        if step_fn is not None:
            sim.core.set_step(step_fn())
    sim.core.reset(env_ids)
    sim.refresh_mass()
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    sim.goal_step[ids] = -1


# ---------------- rule: terminations and rewards ----------------


def _resolve(env):
    """Per env step (cached on common_step_counter): which seat lost by the biscuit rule, and whether the goal terms are
    masked because the biscuit point came first. Returns (lost_peg1, lost_peg2, mask_goal) bool tensors (N,)."""
    sim = getattr(env, "biscuit_sim", None)
    N = env.num_envs
    if sim is None or not sim.core.rule_on:
        z = torch.zeros(N, dtype=torch.bool, device=env.device)
        return z, z, z
    stamp = int(env.common_step_counter)
    cache = getattr(sim, "_resolved", None)
    if cache is not None and cache[0] == stamp:
        return cache[1]
    rs = sim.core.rule_step  # (N, 2), -1 = not yet
    fired = rs >= 0
    # both pegs in the same game: the earlier step wins (a tie: both, i.e. no net point)
    big = torch.iinfo(torch.long).max
    r1 = torch.where(fired[:, 0], rs[:, 0], torch.full_like(rs[:, 0], big))
    r2 = torch.where(fired[:, 1], rs[:, 1], torch.full_like(rs[:, 1], big))
    lost1 = fired[:, 0] & (r1 <= r2)
    lost2 = fired[:, 1] & (r2 <= r1)
    first_rule = torch.minimum(r1, r2)
    g = sim.goal_step
    gm = getattr(env, "goal_model", None)
    if gm is not None and gm.rule:  # a capture in the last physics step of this env step (not yet seen by the sim)
        g = torch.where(gm.captured.any(-1) & (g < 0), torch.full_like(g, sim.core.step_idx), g)
    goal_first = (g >= 0) & (g <= first_rule)
    lost1 = lost1 & ~goal_first
    lost2 = lost2 & ~goal_first
    mask_goal = (lost1 | lost2)  # the biscuit point came first: no goal this step
    out = (lost1, lost2, mask_goal)
    sim._resolved = (stamp, out)
    return out


def biscuits_two_stuck(env, peg: int) -> torch.Tensor:
    """Termination: the peg (0 = Peg_1, the learner's seat 0; 1 = Peg_2) holds >= n_stuck biscuits (first event)."""
    lost1, lost2, _ = _resolve(env)
    return lost1 if int(peg) == 0 else lost2


def biscuit_rule_reward(env, peg: int) -> torch.Tensor:
    """1 where the biscuit termination of that peg fired this step (termination runs before reward), else 0."""
    term = "biscuits_lost" if int(peg) == 0 else "biscuits_won"
    tm = env.termination_manager
    if term not in tm.active_terms:
        return torch.zeros(env.num_envs, device=env.device)
    return tm.get_term(term).float()


def goal_with_biscuit_priority(env, asset_cfg, goal, max_ball_vel: float = 2.0, weight=None, _goal_func=None):
    """A goal term (ball_in_goal) masked where the biscuit point came first in the same env step. Explicit parameters:
    Isaac Lab checks a term's params against the function's signature."""
    out = _goal_func(env, asset_cfg=asset_cfg, goal=goal, max_ball_vel=max_ball_vel, weight=weight)
    _, _, mask = _resolve(env)
    return out & ~mask if out.dtype == torch.bool else out * (~mask).to(out.dtype)


# ---------------- config hook ----------------


def biscuits_block(env_config):
    """env.biscuits as a plain dict when present and enabled, else None."""
    raw = env_config.get("biscuits", None) if hasattr(env_config, "get") else getattr(env_config, "biscuits", None)
    if raw is None:
        return None
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(raw):
            raw = OmegaConf.to_container(raw, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    raw = dict(raw)
    return raw if bool(raw.get("enable", False)) else None


def apply_biscuits_cfg(env_cfg, env_config, opponent_reward_terms: dict | None, hole_y: float, step_dt: float,
                       goal_weight: float = 1000.0) -> list[str]:
    """env.biscuits on: the reset event, the rule's terminations and rewards (player and mirrored opponent), the goal
    priority, and the biscuit sprites for the renderer. Call after apply_sim_fidelity_cfg and the goal-hole move, before
    gym.make. goal_weight: |rewards.goal_scored.weight| (the rule's default point size). Sets
    env_cfg.biscuit_rule_weight (the trainer adds the two terms to the CurriculumWrapper's rewards with it) and
    env_cfg.biscuit_sprite_dir (the renderer)."""
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import TerminationTermCfg as DoneTerm

    blk = biscuits_block(env_config)
    if blk is None:
        return []
    notes = []
    # 2026-11-18 (new recipe): with the board fix (env.board_geometry, board_geometry.py) the biscuits use its end-wall
    # faces instead of the old measured ones (y +0.2151 / -0.2089); the side walls stay.
    from klask_rl.tasks.manager_based.klask_rl.board_geometry import board_geometry_block

    _bg = board_geometry_block(env_config)
    if _bg is not None:
        _neg, _pos = _bg["end_wall_face_y"]
        blk = dict(blk)
        blk["walls"] = {**merged_cfg(blk)["walls"], "y_pos": float(_pos), "y_neg": -float(_neg)}
        notes.append(f"Biscuit end walls from env.board_geometry: y = {float(_neg):+.4f} / {float(_pos):+.4f}")
    c = merged_cfg(blk)
    # goal circles exactly as the goal terminations test them
    gs = getattr(env_cfg.terminations, "goal_scored", None)
    gc = getattr(env_cfg.terminations, "goal_conceded", None)
    centres, radius, vmax = [], 0.01905, 5.0
    for t in (gs, gc):
        if t is not None:
            g = t.params["goal"]
            centres.append([float(g[0]), float(g[1])])
            radius = float(g[2])
            vmax = float(t.params.get("max_ball_vel", vmax))
    env_cfg.events.reset_biscuits = EventTerm(func=reset_biscuits, mode="reset", params={
        "cfg": blk, "hole_y": float(hole_y), "goal_centres": centres or None, "goal_radius": radius,
        "goal_max_vel": vmax})
    rule = c["rule"]
    if bool(rule.get("enable", True)):
        env_cfg.terminations.biscuits_lost = DoneTerm(func=biscuits_two_stuck, params={"peg": 0})
        env_cfg.terminations.biscuits_won = DoneTerm(func=biscuits_two_stuck, params={"peg": 1})
        # goal terms (terminations, rewards, opponent rewards) yield to a biscuit point that came first
        groups = [env_cfg.terminations, getattr(env_cfg, "rewards", None)]
        for grp in groups:
            if grp is None:
                continue
            for name in ("goal_scored", "goal_conceded"):
                term = getattr(grp, name, None)
                if term is not None and term.func is not goal_with_biscuit_priority:
                    term.params = {"_goal_func": term.func, **term.params}
                    term.func = goal_with_biscuit_priority
        if opponent_reward_terms is not None:
            for name in ("goal_scored", "goal_conceded"):
                term = opponent_reward_terms.get(name)
                if term is not None and term.func is not goal_with_biscuit_priority:
                    term.params = {"_goal_func": term.func, **term.params}
                    term.func = goal_with_biscuit_priority
        pr = rule.get("point_reward", "goal")
        w = abs(float(goal_weight)) if (pr == "goal" or pr is None) else float(pr) / float(step_dt)
        env_cfg.biscuit_rule_weight = w
        env_cfg.rewards.biscuits_lost = RewTerm(func=biscuit_rule_reward, params={"peg": 0}, weight=-w)
        env_cfg.rewards.biscuits_won = RewTerm(func=biscuit_rule_reward, params={"peg": 1}, weight=w)
        if opponent_reward_terms is not None:
            opponent_reward_terms["biscuits_lost"] = RewTerm(func=biscuit_rule_reward, params={"peg": 1}, weight=0.0)
            opponent_reward_terms["biscuits_won"] = RewTerm(func=biscuit_rule_reward, params={"peg": 0}, weight=0.0)
        notes.append(f"Biscuit rule: >= {int(rule.get('n_stuck', 2))} stuck on a peg ends the point, "
                     f"{w * step_dt:+.1f} per point (weight {w:.0f}); first event wins against a goal")
    # renderer: biscuit sprites
    sd = c.get("sprite_dir")
    if sd is None and getattr(env_cfg, "sprite_dir", None):
        import os

        sd = os.path.join(env_cfg.sprite_dir, "biscuit")
    env_cfg.biscuit_sprite_dir = sd
    core = BiscuitCore(blk, 1, "cpu", hole_y=hole_y)
    if core.fraction_schedule is not None:  # 2026-11-19 (v4)
        notes.append("Biscuit share SCHEDULED (env.biscuits.fraction_schedule; env.biscuits.fraction ignored): " +
                     " -> ".join(f"{f:.0%} at step {st:,}" for st, f in core.fraction_schedule) +
                     " (linear in the trainer's env step, clamped outside)")
    _share = "a scheduled share" if core.fraction_schedule is not None else f"{float(c['fraction']):.0%}"
    notes.append(
        f"Biscuits ON in {_share} of games: r {core.r * 1000:.2f} mm, m {core.m * 1000:.2f} g, pull "
        f"n {core.law.n} h {math.sqrt(core.law.h2) * 1000:.1f} mm (static jump {core.law.d_static * 1000:.1f} mm, hold "
        f"{core.a_hold:.1f} m/s^2), mu_s {core.mu_s} mu_k {core.mu_k}, e peg/ball/wall {core.e_peg}/{core.e_ball}/"
        f"{core.e_wall}, sprites {sd}")
    if core.dr_on:
        notes.append("Biscuit domain randomization ON (per env and game, safe side): " +
                     ", ".join(f"{k} {lo:g}-{hi:g}" for k, (lo, hi) in core.dr_rng.items()) + " (friction >= 1 / pull_ratio)")
    for n_ in notes:
        print(n_, flush=True)
    return notes
