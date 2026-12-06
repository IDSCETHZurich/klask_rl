"""Sim-fidelity options of the s2r12b table fine-tune (built 2026-10-30: serve kick-offs, ball physics fitted to
the real table). Both default OFF: nothing here runs unless the Hydra env block enables it.

``env.serve_reset`` - the real table's point start (rig session 2026-10-30, 27 games, 153 point starts): after a point the
    arm stays where the point ended and a human puts the ball down AT REST, mostly near a wall (42 serves: median 2.5 cm
    from a wall, IQR 1.0-6.6; corners 11, side walls 13, end walls 6, open 12; robot half 20 / user half 22). At every
    episode reset (after the first) both pegs keep their joint positions (velocity zeroed; a peg left inside its goal is
    moved just outside it, as the human takes it out on the rig), the serving half is drawn 50/50, the ball is placed at
    rest in that half from the real placement distribution, and on ``p_peg_near`` of the serves the server's peg is put
    4-6 cm from the ball on the board-centre side (practise balls at walls and corners). An env's first
    reset, and ``1 - p_serve`` of the later ones, use the ordinary kick-off (pegs and ball reset as before).
``env.ball_physics`` - ball/wall physics fitted to the rig (raw detections, game g27): wall restitution and friction via the
    Wall_* material (per game +-spread), and one of two ball-board models (``ball_model``):
    ``drag_curve`` (default; the s2r12b build of 2026-10-30): a speed-dependent rolling deceleration added on top of
        PhysX by a per physics-step force (and the matching torque, so a rolling ball keeps rolling) on the ball: the
        configured ``decel`` table is the TOTAL deceleration wanted at each speed, ``native_decel`` the deceleration
        PhysX already produces (measured with scripts/experiments/sim_fidelity/ball_physics_test.py), and the drag adds
        max(0, scale * decel - native); ``scale`` is drawn per game in 1 +- decel_spread. The Ground material is NOT
        changed.
    ``slide_roll`` (sys-ID Level 1, 2026-10-30; rig strike test: after a hit the ball slides at 1.2-2.3 m/s^2, then
        rolls on at 5/7 of its launch speed and slows only 0.10-0.20 m/s^2): PhysX's own solid sphere (inertia 2/5 m r^2,
        checked) with (a) the ball's spin cap raised from PhysX's 100 rad/s (= rolling at 0.7 m/s; faster balls could
        never roll) to ``max_angular_velocity`` (default 1000 rad/s), (b) the ball-board sliding friction set through the
        Ground material so that the combined (averaged) dynamic friction with the ball's own material is
        ``sliding_friction`` (static = ``sliding_static_ratio`` x that), per game x U(1 +- sliding_friction_spread), and
        (c) a constant rolling resistance ``rolling_decel`` [m/s^2] (x U(1 +- rolling_decel_spread) per game) applied
        as the drag above with a flat table: a force on the centre plus the torque that removes the same rolling speed,
        so it slows v and omega*r alike and does not change when a sliding ball starts to roll. The Ground material is
        shared with the pegs' contacts with the board; its friction does not change the arm's motion (checked with
        ball_physics_test.py --peg-check).
    ``peg_restitution: [lo, hi]`` (optional, both models): the ball-peg restitution drawn per game and peg, uniform in
        [lo, hi] (rig strike test: 0.48 median, quartiles 0.33 / 0.89; the sim had 0.75). PhysX averages two
        materials' restitutions by default, which cannot reach 0.25-0.9 with the ball at 0.8, so the ball's material
        becomes restitution 1.0 with combine mode "min" (it wins over "average"): every ball contact then takes the
        OTHER body's restitution. To keep every other ball contact exactly as before, the walls, the Ground and the
        sliders get the value the old average gave, (ball_restitution_nominal + their own) / 2, and the pegs get the
        drawn ball-peg value. Peg-wall and peg-ground restitution change slightly (irrelevant: peg_wall_gap, joints).

``peg_restitution_speed`` (optional, sys-ID audit 2026-11-18): the rig's ball-peg
        restitution falls with the impact speed (lively soft hits, dead hard ones), which no per-game constant can
        give. PhysX resolves the contact with a fixed ball-peg restitution ``physx_e`` (the peg_restitution scheme
        above with lo = hi), then PegRestitutionRescale rescales the ball's outgoing NORMAL velocity relative to the
        peg's pre-contact velocity to e(w) * w, w the normal approach speed, e(w) = e_hi up to w0, linear to e_lo at
        w1, e_lo beyond, times a per-game and peg factor U(factor). Tangential velocity and spin stay PhysX's. It
        replaces the U(lo, hi) draw when enabled.
    ``peg_friction`` (optional, same audit): the combined (averaged) ball-peg friction, dynamic ``dynamic`` and static
        ``static_ratio`` x that, through the Peg_* materials (the rig's friction impulse ratio was ~2x the sim's).

``env.serve_reset.mode: mixed_rest`` (v5, 2026-11-19; student: "initialize at random positions with 0 ball speed and then
    if ball stays quiet agent looses", "make sure ball doesnt start too close to center"): at every point start, with
    probability ``rest.p`` (default 0.5) a random REST start (reset_mixed_rest / sample_rest_start: ball at rest, zero
    velocity and spin, uniform in a random half with |y| >= 5 cm, >= 1.5 cm from the wall faces and >= 4 cm from both
    hole centres; each peg uniform in its own command brake box within the joint limits, outside its own-goal keep-out
    and >= 5 cm from the ball), else the corner kick below, unchanged. The dead-ball rule then makes the player whose
    half the ball lies in go and hit it. Off unless this mode is chosen; the corner_kick and mixed modes are untouched.
``env.serve_reset.hold_until_touch: true`` (v5, 2026-11-19; student: "the first ball is fully quiet regardless of the
    inclinations"): at every point start (any serve_reset mode) the ball, placed at rest, STAYS at rest whatever the
    table tilt until it is first touched: StartHold leaves the tilt's in-plane gravity out of the ball's force for the
    held envs, and releases an env for good when a peg centre comes within ball r + peg r + 2 mm of the ball centre or
    the ball moves faster than 0.01 m/s (another body, e.g. a biscuit, hit it). After that the normal physics, tilt
    and static hold apply. The dead-ball rule still applies to a held ball. Needs a ball drag (the tilt rides on it).

``apply_sim_fidelity_cfg`` reads both blocks and sets the env's event terms; train_dreamer.py and evaluation.py call it
before gym.make, so evaluations and tournaments build the same env as training.
"""

from __future__ import annotations

import math
import time

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

# Board geometry of klask_new.usd (scripts/experiments/sim_fidelity/inspect_board.py and ball_physics_test.py,
# 2026-10-30): side walls at x = +-0.16, end walls at y = +-0.21 in the USD, but in the simulated articulation the wall
# faces measured with a slow ball are at y = +0.2151 / -0.2089 (the +y end wall ~5 mm further out): the serve sampler's
# defaults half_y_pos / half_y_neg. Board surface z = 0.025.
BALL_RADIUS = 0.007
PEG_RADIUS = 0.0075
BALL_Z = 0.032
GOAL_RADIUS = 0.01905  # in_goal / ball_in_goal circle radius (KLASK_PARAMS goals)

_PEG_JOINTS = (("slider_to_peg_1", "ground_to_slider_1"), ("slider_to_peg_2", "ground_to_slider_2"))
_CATEGORIES = ("corner", "side", "end", "open")


def _block(env_config, name):
    """env.<name> as a plain dict when present and enabled, else None."""
    raw = env_config.get(name, None) if hasattr(env_config, "get") else getattr(env_config, name, None)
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


# ----------------------------------------------------------------------------------------------------------------------
# Serve kick-off
# ----------------------------------------------------------------------------------------------------------------------


def _truncated_lognormal(n, median, sigma, hi, lo, device, gen=None):
    """n draws of a log-normal (median, sigma in log space) restricted to <= hi (inverse CDF), values below lo set to lo
    (a ball put against the wall: the pile-up of real serves within ~1 cm)."""
    mu = math.log(median)
    normal = torch.distributions.Normal(0.0, 1.0)
    p_hi = float(normal.cdf(torch.tensor((math.log(hi) - mu) / sigma)))
    u = torch.rand(n, device=device, generator=gen) * p_hi
    z = normal.icdf(u.clamp(1e-6, 1 - 1e-6))
    return torch.exp(mu + sigma * z).clamp(min=lo)


def sample_serve_ball(
    n: int,
    side: torch.Tensor,
    category: torch.Tensor,
    *,
    candidates: int,
    half_x: float,
    half_y_pos: float,
    half_y_neg: float,
    min_abs_y: float,
    wall_dist_median: float,
    wall_dist_sigma: float,
    near_wall_max: float,
    device,
):
    """Candidate ball positions (n, candidates, 2) for the given serving sides (+-1) and placement categories
    (0 corner, 1 side wall, 2 end wall, 3 open). Distances are ball CENTRE to wall face, as the rig's tracker reports."""
    k = candidates
    lo = BALL_RADIUS + 0.0005
    L = torch.where(side > 0, torch.full_like(side, half_y_pos), torch.full_like(side, half_y_neg))[:, None].expand(n, k)
    d = _truncated_lognormal(n * k, wall_dist_median, wall_dist_sigma, near_wall_max, lo, device).view(n, k)
    u1 = torch.rand(n, k, device=device)
    u2 = torch.rand(n, k, device=device)
    sgn = torch.where(torch.rand(n, k, device=device) < 0.5, -1.0, 1.0)
    cat = category[:, None].expand(n, k)
    x = torch.zeros(n, k, device=device)
    yp = torch.zeros(n, k, device=device)  # distance from the midline into the serving half
    # side wall: x at the wall, y anywhere along it short of the corner zone
    m = cat == 1
    x = torch.where(m, sgn * (half_x - d), x)
    yp = torch.where(m, min_abs_y + u1 * (L - near_wall_max - min_abs_y), yp)
    # end wall: y at the wall, x short of the corner zones
    m = cat == 2
    x = torch.where(m, (2 * u1 - 1) * (half_x - near_wall_max), x)
    yp = torch.where(m, L - d, yp)
    # corner: the nearest wall at d, the other one at U(d, near_wall_max); which wall is nearest is random
    m = cat == 0
    d2 = d + u2 * (near_wall_max - d).clamp(min=0.0)
    side_first = torch.rand(n, k, device=device) < 0.5
    dx = torch.where(side_first, d, d2)
    dy = torch.where(side_first, d2, d)
    x = torch.where(m, sgn * (half_x - dx), x)
    yp = torch.where(m, L - dy, yp)
    # open: uniform where every wall is farther than near_wall_max
    m = cat == 3
    x = torch.where(m, (2 * u1 - 1) * (half_x - near_wall_max), x)
    yp = torch.where(m, min_abs_y + u2 * (L - near_wall_max - min_abs_y), yp)
    y = side[:, None] * yp
    return torch.stack((x, y), dim=-1)


def _first_valid(cand: torch.Tensor, valid: torch.Tensor):
    """(n, k, 2), (n, k) bool -> (n, 2) first valid candidate and (n,) bool any valid."""
    any_valid = valid.any(dim=1)
    idx = torch.argmax(valid.to(torch.int8), dim=1)
    pick = cand[torch.arange(cand.shape[0], device=cand.device), idx]
    return pick, any_valid


def reset_serve(
    env,
    env_ids: torch.Tensor,
    kickoff_ball_func,
    kickoff_ball_params: dict,
    kickoff_pegs: list,
    p_serve: float = 1.0,
    p_peg_near: float = 0.5,
    peg_near_dist: tuple = (0.04, 0.06),
    peg_near_spread_deg: float = 60.0,
    category_weights: tuple = (11.0, 13.0, 6.0, 12.0),
    wall_dist_median: float = 0.025,
    wall_dist_sigma: float = 1.4,
    near_wall_max: float = 0.05,
    min_abs_y: float = 0.03,
    goal_y: float = 0.17,
    ball_goal_clear: float = 0.031,
    ball_peg_clear: float = 0.02,
    peg_goal_clear: float = 0.032,
    peg_box_x: tuple = (-0.15, 0.15),
    peg_box_y: tuple = (0.03, 0.20),
    half_x: float = 0.16,
    half_y_pos: float = 0.2151,
    half_y_neg: float = 0.2089,
    candidates: int = 64,
):
    """Episode reset with the real table's serve (module docstring). Replaces the ball reset event; the four peg reset
    events are removed by ``apply_sim_fidelity_cfg`` and re-done here only for kick-off resets.

    kickoff_ball_func / kickoff_ball_params: the ball reset the env had before (reset_root_state_uniform or
    reset_ball_outside_midline_band with its pose/velocity ranges); kickoff_pegs: [(joint name, (lo, hi)), ...] of the
    four removed peg reset events. peg_box_x / peg_box_y: where the server's peg may be put (x, and |y| from the
    midline), inside the wall brake's box. Per-env bookkeeping of the last reset is kept in ``env.serve_info``."""
    klask: Articulation = env.scene["klask"]
    ball: RigidObject = env.scene["ball"]
    dev = env.device
    N = env.num_envs
    env_ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    n = len(env_ids)
    if n == 0:
        return
    if not hasattr(env, "_serve_jids"):
        env._serve_jids = [[klask.find_joints([j])[0][0] for j in pair] for pair in _PEG_JOINTS]
        env._serve_ready = torch.zeros(N, dtype=torch.bool, device=dev)
        env.serve_info = {
            "serve": torch.zeros(N, dtype=torch.bool, device=dev),
            "side": torch.zeros(N, device=dev),
            "category": torch.full((N,), -1, dtype=torch.long, device=dev),
            "peg_near": torch.zeros(N, dtype=torch.bool, device=dev),
            "peg_moved_from_goal": torch.zeros(N, 2, dtype=torch.bool, device=dev),
            "fallback": torch.zeros(N, dtype=torch.bool, device=dev),
            "count_serves": 0,
            "count_kickoffs": 0,
            "count_fallbacks": 0,
        }
    info = env.serve_info
    jids = env._serve_jids
    serve = env._serve_ready[env_ids] & (torch.rand(n, device=dev) < float(p_serve))
    kick_ids, serve_ids = env_ids[~serve], env_ids[serve]

    # --- kick-off resets: the env's previous peg and ball resets ---
    if len(kick_ids) > 0:
        _kickoff(env, klask, kick_ids, kickoff_ball_func, kickoff_ball_params, kickoff_pegs)
        info["count_kickoffs"] += len(kick_ids)

    info["serve"][env_ids] = serve
    info["category"][kick_ids] = -1
    info["peg_near"][kick_ids] = False
    info["peg_moved_from_goal"][kick_ids] = False
    info["fallback"][kick_ids] = False
    env._serve_ready[env_ids] = True
    m = len(serve_ids)
    if m == 0:
        return
    info["count_serves"] += m

    # --- serves: the pegs stay where the point ended ---
    all_j = [jids[0][0], jids[0][1], jids[1][0], jids[1][1]]
    q = klask.data.joint_pos[serve_ids][:, all_j].clone()  # (m, 4): peg1 x, y, peg2 x, y
    pegs = torch.stack((q[:, 0:2], q[:, 2:4]), dim=1)  # (m, 2, 2) board frame (prismatic joints, centre = 0)
    goal_c = torch.tensor([[0.0, -goal_y], [0.0, goal_y]], device=dev)  # own goal of peg 1 / peg 2
    moved = torch.zeros(m, 2, dtype=torch.bool, device=dev)
    for p in range(2):
        rel = pegs[:, p] - goal_c[p]
        dist = rel.norm(dim=-1)
        inside = dist < peg_goal_clear
        if inside.any():
            toward_centre = torch.tensor([0.0, 1.0 if p == 0 else -1.0], device=dev).expand(m, 2)
            direction = torch.where((dist > 1e-4)[:, None], rel / dist.clamp(min=1e-6)[:, None], toward_centre)
            pegs[:, p] = torch.where(inside[:, None], goal_c[p] + peg_goal_clear * direction, pegs[:, p])
            moved[:, p] = inside

    # --- the serving half and the ball's placement ---
    side = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
    w = torch.as_tensor(category_weights, dtype=torch.float32, device=dev)
    category = torch.multinomial(w / w.sum(), m, replacement=True)
    cand = sample_serve_ball(
        m, side, category, candidates=candidates, half_x=half_x, half_y_pos=half_y_pos, half_y_neg=half_y_neg,
        min_abs_y=min_abs_y, wall_dist_median=wall_dist_median, wall_dist_sigma=wall_dist_sigma,
        near_wall_max=near_wall_max, device=dev,
    )
    goal_side = torch.stack((torch.zeros(m, device=dev), side * goal_y), dim=-1)
    valid = (cand - goal_side[:, None]).norm(dim=-1) >= ball_goal_clear
    for p in range(2):
        valid &= (cand - pegs[:, p][:, None]).norm(dim=-1) >= ball_peg_clear
    ball_xy, ok = _first_valid(cand, valid)

    # --- the server's peg next to the ball (p_peg_near) ---
    server = (side > 0).long()  # 0 = peg 1 (y < 0 half), 1 = peg 2
    near = ok & (torch.rand(m, device=dev) < float(p_peg_near))
    if near.any():
        k = candidates
        to_centre = -ball_xy
        base = torch.atan2(to_centre[:, 1], to_centre[:, 0])[:, None]
        ang = base + (2 * torch.rand(m, k, device=dev) - 1) * math.radians(peg_near_spread_deg)
        dist = peg_near_dist[0] + torch.rand(m, k, device=dev) * (peg_near_dist[1] - peg_near_dist[0])
        pc = ball_xy[:, None] + dist[..., None] * torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)
        yp = pc[..., 1] * side[:, None]  # distance into the server's half
        pvalid = (pc[..., 0] >= peg_box_x[0]) & (pc[..., 0] <= peg_box_x[1])
        pvalid &= (yp >= peg_box_y[0]) & (yp <= peg_box_y[1])
        pvalid &= (pc - goal_side[:, None]).norm(dim=-1) >= peg_goal_clear
        peg_xy, pok = _first_valid(pc, pvalid)
        near &= pok
        rows = torch.arange(m, device=dev)
        cur = pegs[rows, server]
        pegs[rows, server] = torch.where(near[:, None], peg_xy, cur)
        moved[rows, server] = moved[rows, server] & ~near

    # --- write the pegs (positions kept or moved, at rest) ---
    q_new = torch.stack((pegs[:, 0, 0], pegs[:, 0, 1], pegs[:, 1, 0], pegs[:, 1, 1]), dim=-1)
    limits = klask.data.soft_joint_pos_limits[serve_ids][:, all_j]
    q_new = torch.max(torch.min(q_new, limits[..., 1]), limits[..., 0])
    klask.write_joint_state_to_sim(q_new, torch.zeros_like(q_new), joint_ids=all_j, env_ids=serve_ids)

    # --- write the ball at rest (no valid placement -> the ordinary kick-off ball for that env) ---
    good, bad = serve_ids[ok], serve_ids[~ok]
    if len(good) > 0:
        root = ball.data.default_root_state[good].clone()
        root[:, 0:2] = ball_xy[ok] + env.scene.env_origins[good, 0:2]
        root[:, 2] = BALL_Z + env.scene.env_origins[good, 2]
        root[:, 7:13] = 0.0
        ball.write_root_pose_to_sim(root[:, 0:7], env_ids=good)
        ball.write_root_velocity_to_sim(root[:, 7:13], env_ids=good)
    if len(bad) > 0:
        params = dict(kickoff_ball_params)
        params.setdefault("asset_cfg", SceneEntityCfg("ball"))
        kickoff_ball_func(env, bad, **params)
        info["count_fallbacks"] += len(bad)

    info["side"][serve_ids] = side
    info["category"][serve_ids] = category
    info["peg_near"][serve_ids] = near
    info["peg_moved_from_goal"][serve_ids] = moved
    info["fallback"][serve_ids] = ~ok


def reset_corner_kick(env, env_ids, half_x=0.16, half_y=0.21, arc_radius=0.05,
                      peg_x=0.145, peg_y=0.195):
    """Every reset: each peg in a random own back corner; ball at rest on the serving corner arc midpoint.

    Painted arc radius 5 cm, midpoint at 45 degrees. The serving half is random. Peg centres are inset enough
    to remain inside the command brake box and clear the walls. No first-reset exception or mixed starts.
    """
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if not len(ids):
        return
    klask, ball = env.scene["klask"], env.scene["ball"]
    n, dev = len(ids), env.device
    jids = [klask.find_joints([name])[0][0] for pair in _PEG_JOINTS for name in pair]
    signs = torch.where(torch.rand(n, 2, device=dev) < 0.5, -1.0, 1.0)
    q = torch.stack((signs[:, 0] * peg_x, torch.full((n,), -peg_y, device=dev),
                     signs[:, 1] * peg_x, torch.full((n,), peg_y, device=dev)), -1)
    limits = klask.data.soft_joint_pos_limits[ids][:, jids]
    if not bool(((q >= limits[..., 0]) & (q <= limits[..., 1])).all()):
        raise ValueError("Corner-kick peg placement exceeds joint limits")
    klask.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=jids, env_ids=ids)
    server = torch.randint(2, (n,), device=dev)
    side = server * 2 - 1
    inset = float(arc_radius) / math.sqrt(2.0)
    xy = torch.stack((signs[torch.arange(n, device=dev), server] * (half_x - inset),
                      side * (half_y - inset)), -1)
    root = ball.data.default_root_state[ids].clone()
    root[:, :2] = xy + env.scene.env_origins[ids, :2]
    root[:, 2] = BALL_Z + env.scene.env_origins[ids, 2]
    root[:, 7:13] = 0.0
    ball.write_root_pose_to_sim(root[:, :7], env_ids=ids)
    ball.write_root_velocity_to_sim(root[:, 7:13], env_ids=ids)
    env.corner_kick_info = {"env_ids": ids.clone(), "server": server, "ball_xy": xy,
                            "peg_xy": q, "arc_radius": float(arc_radius)}


# ----------------------------------------------------------------------------------------------------------------------
# Random rest starts (v5, 2026-11-19; env.serve_reset.mode mixed_rest, OFF unless that mode is chosen)
# ----------------------------------------------------------------------------------------------------------------------
# Student 2026-11-19: on the real table the policy often does not start moving when the ball lies still. "We should also
# initialize at random positions with 0 ball speed and then if ball stays quiet agent loses"; "make sure ball doesnt
# start too close to center otherwise they cant hit it right". The dead-ball rule (v3: the ball moved < 20 mm in 2 s, a
# full point to the other side when it rests in one half, the 15 mm midline strip exempt) then makes the player whose
# half the ball lies in go and hit it.

REST_HIST_X = (-0.16, 0.16, 8)  # bins of the logged start histograms: x 4 cm (side wall to side wall)
REST_HIST_Y = (-0.21, 0.21, 21)  # y 2 cm (end wall to end wall); row 10 is the midline bin [-0.01, 0.01]
REST_DEFAULTS = {
    "p": 0.5,  # share of point starts that are rest starts (the rest: the corner kick, unchanged)
    "mid_clear": 0.05,  # ball centre at least this far from the centre line (student: not too close to the centre)
    "wall_clear": 0.015,  # ball centre at least this far from every wall face (ball r 7 mm: an 8 mm gap at the closest)
    "goal_clear": 0.04,  # ball centre at least this far from each goal-hole centre
    "peg_ball_clear": 0.05,  # peg centre at least this far from the ball centre
    "candidates": 64,  # rejection-sampling candidates per env (first valid = uniform over the valid region)
}


def _first_valid_k(cand: torch.Tensor, valid: torch.Tensor):
    """(n, k, d), (n, k) bool -> (n, d) first valid candidate (row 0 when none) and (n,) any valid."""
    idx = torch.argmax(valid.to(torch.int8), dim=1)
    return cand[torch.arange(cand.shape[0], device=cand.device), idx], valid.any(dim=1)


def sample_rest_start(
    n: int,
    *,
    half_x: float,
    wall_y: tuple,
    goal_y: float,
    peg_boxes: torch.Tensor,
    keepout_centres: torch.Tensor,
    keepout_radius: float,
    mid_clear: float = 0.05,
    wall_clear: float = 0.015,
    goal_clear: float = 0.04,
    peg_ball_clear: float = 0.05,
    candidates: int = 64,
    device="cpu",
    gen: torch.Generator | None = None,
) -> dict:
    """Random rest starts for n envs (pure torch, no simulator; board frame: x across, y along, peg 1 owns y < 0).

    Ball: a uniformly random half (50/50), then uniform over that half's region with |y| >= mid_clear, every wall face
    (side walls +-half_x, end walls wall_y = (neg, pos)) >= wall_clear away and both goal-hole centres (0, -+goal_y)
    >= goal_clear away. Pegs: each uniform in its own box ``peg_boxes`` ((2, 2, 2) or (n, 2, 2, 2): peg, [lo, hi],
    axis; the command brake box intersected with the joint limits), outside its own-goal keep-out circle
    (``keepout_centres`` (2, 2), ``keepout_radius``) and >= peg_ball_clear from the ball. Rejection sampling with
    ``candidates`` iid draws (the first valid draw is uniform over the valid region).

    Returns {"side": (n,) -1/+1, "ball_xy": (n, 2), "peg_xy": (n, 2, 2) [peg 1, peg 2], "ok": (n,) bool}."""
    k = int(candidates)
    boxes = torch.as_tensor(peg_boxes, dtype=torch.float32, device=device)
    if boxes.dim() == 3:
        boxes = boxes[None].expand(n, 2, 2, 2)
    kc = torch.as_tensor(keepout_centres, dtype=torch.float32, device=device)
    side = torch.where(torch.rand(n, device=device, generator=gen) < 0.5, -1.0, 1.0)
    face = torch.where(side > 0, torch.full_like(side, float(wall_y[1])), torch.full_like(side, -float(wall_y[0])))
    y_lo = torch.full_like(side, float(mid_clear))
    y_hi = face - float(wall_clear)
    x_hi = float(half_x) - float(wall_clear)
    u = torch.rand(n, k, 2, device=device, generator=gen)
    bx = (2 * u[..., 0] - 1) * x_hi
    by = side[:, None] * (y_lo[:, None] + u[..., 1] * (y_hi - y_lo)[:, None])
    cand = torch.stack((bx, by), -1)  # (n, k, 2)
    valid = torch.ones(n, k, dtype=torch.bool, device=device)
    for gy in (-float(goal_y), float(goal_y)):
        valid &= torch.hypot(cand[..., 0], cand[..., 1] - gy) >= float(goal_clear)
    ball_xy, ok = _first_valid_k(cand, valid)
    pegs = []
    for p in range(2):
        lo, hi = boxes[:, p, 0], boxes[:, p, 1]  # (n, 2)
        up = torch.rand(n, k, 2, device=device, generator=gen)
        pc = lo[:, None] + up * (hi - lo)[:, None]
        pv = (pc - kc[p]).norm(dim=-1) >= float(keepout_radius)
        pv &= (pc - ball_xy[:, None]).norm(dim=-1) >= float(peg_ball_clear)
        pv &= (hi >= lo).all(-1)[:, None]
        xy, pok = _first_valid_k(pc, pv)
        pegs.append(xy)
        ok = ok & pok
    return {"side": side, "ball_xy": ball_xy, "peg_xy": torch.stack(pegs, 1), "ok": ok}


def rest_start_params(rest_raw, env_config, goal_y: float) -> dict:
    """The rest-start parameters from env.serve_reset.rest (each optional; REST_DEFAULTS) and the env block.

    Geometry not given in the rest block comes from the env: the end-wall faces from env.board_geometry when it is on
    (else the measured faces of the unmodified articulation, -0.2089 / +0.2151), the peg box and the own-goal keep-out
    from env.collision_avoidance (the command brake box in a player's own frame, peg 2 mirrored; the keep-out radius
    when > 0, else 0.035 m, so a peg never starts in its own goal)."""
    rest = dict(rest_raw or {})
    out = {key: float(rest.get(key, val)) for key, val in REST_DEFAULTS.items()}
    out["candidates"] = int(out["candidates"])
    if not 0.0 <= out["p"] <= 1.0:
        raise ValueError(f"env.serve_reset.rest.p must be in [0, 1], got {out['p']}")
    ca = _block(env_config, "collision_avoidance") or {}
    out["half_x"] = float(rest.get("half_x", 0.16))
    if rest.get("wall_y") is not None:
        out["wall_y"] = tuple(float(v) for v in rest["wall_y"])
    else:
        from klask_rl.tasks.manager_based.klask_rl.board_geometry import OLD_FACES, board_geometry_block

        bg = board_geometry_block(env_config)
        out["wall_y"] = tuple(bg["end_wall_face_y"]) if bg is not None else tuple(OLD_FACES)
    out["goal_y"] = float(rest.get("goal_y", goal_y))
    out["peg_box_x"] = tuple(float(v) for v in rest.get("peg_box_x", ca.get("box_x", (-0.15, 0.15))))
    out["peg_box_y"] = tuple(float(v) for v in rest.get("peg_box_y", ca.get("box_y", (-0.20, -0.03))))
    ko_r = float(ca.get("keepout_radius", 0.0) or 0.0)
    out["keepout_radius"] = float(rest.get("keepout_radius", ko_r if ko_r > 0 else 0.035))
    out["keepout_center"] = tuple(float(v) for v in rest.get("keepout_center", ca.get("keepout_center", (0.0, -0.1765))))
    bx, by = out["peg_box_x"], out["peg_box_y"]
    if not (bx[0] < bx[1] and by[0] < by[1] < 0.0):
        raise ValueError(f"env.serve_reset.rest: peg box must lie in peg 1's own half (y < 0), got x {bx}, y {by}")
    if not (out["wall_y"][0] < -out["mid_clear"] - out["wall_clear"] and out["wall_y"][1] > out["mid_clear"] + out["wall_clear"]):
        raise ValueError(f"env.serve_reset.rest: no room for the ball between the margins and the walls {out['wall_y']}")
    return out


def rest_peg_boxes(params: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(2, 2, 2) peg boxes [peg, lo/hi, axis] and (2, 2) keep-out centres in the board frame. Peg 1's own frame is the
    board frame; peg 2's is turned 180 degrees (x, y) -> (-x, -y), as CommandWallBrakeWrapper treats it."""
    (x0, x1), (y0, y1) = params["peg_box_x"], params["peg_box_y"]
    kx, ky = params["keepout_center"]
    boxes = torch.tensor([[[x0, y0], [x1, y1]], [[-x1, -y1], [-x0, -y0]]], dtype=torch.float32)
    centres = torch.tensor([[kx, ky], [-kx, -ky]], dtype=torch.float32)
    return boxes, centres


def _rest_hist_index(xy: torch.Tensor) -> torch.Tensor:
    """Flat histogram bin (REST_HIST_Y rows x REST_HIST_X columns) of each (.., 2) position, clamped to the edges."""
    (x0, x1, nx), (y0, y1, ny) = REST_HIST_X, REST_HIST_Y
    ix = ((xy[..., 0] - x0) / ((x1 - x0) / nx)).floor().long().clamp(0, nx - 1)
    iy = ((xy[..., 1] - y0) / ((y1 - y0) / ny)).floor().long().clamp(0, ny - 1)
    return iy * nx + ix


def reset_mixed_rest(env, env_ids, corner: dict | None = None, rest: dict | None = None):
    """Point start of env.serve_reset.mode mixed_rest: with probability rest["p"] a random rest start (sample_rest_start:
    ball at rest with zero velocity and spin, both pegs placed at rest), otherwise exactly reset_corner_kick(**corner).
    A rest start without a valid draw (never seen; counted) falls back to the corner kick.

    Bookkeeping in ``env.rest_start_info`` (read by train_dreamer's env/rest_start_* log): per env the last start
    (rest flag, side, ball and peg positions); counters and position histograms (bins REST_HIST_X x REST_HIST_Y, on the
    env's device) since the env was built."""
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if not len(ids):
        return
    corner = dict(corner or {})
    rest = dict(rest or {})
    klask, ball = env.scene["klask"], env.scene["ball"]
    n, dev, N = len(ids), env.device, env.num_envs
    info = getattr(env, "rest_start_info", None)
    if info is None:
        nb = REST_HIST_X[2] * REST_HIST_Y[2]
        boxes, centres = rest_peg_boxes(rest)
        info = env.rest_start_info = {
            "rest": torch.zeros(N, dtype=torch.bool, device=dev),
            "side": torch.zeros(N, device=dev),
            "ball_xy": torch.zeros(N, 2, device=dev),
            "peg_xy": torch.zeros(N, 2, 2, device=dev),
            "count_starts": 0, "count_rest": 0, "count_fallbacks": 0, "count_rest_neg": 0, "count_rest_pos": 0,
            "hist_ball": torch.zeros(nb, dtype=torch.long, device=dev),
            "hist_peg": torch.zeros(nb, dtype=torch.long, device=dev),
            "hist_bins": {"x": list(REST_HIST_X), "y": list(REST_HIST_Y)},
            "params": dict(rest),
            "_boxes": boxes.to(dev), "_centres": centres.to(dev),
            "_jids": [klask.find_joints([name])[0][0] for pair in _PEG_JOINTS for name in pair],
        }
    jids = info["_jids"]
    is_rest = torch.rand(n, device=dev) < float(rest.get("p", REST_DEFAULTS["p"]))
    rest_ids = ids[is_rest]
    m = len(rest_ids)
    fallback_ids = rest_ids[:0]
    if m > 0:
        lim = klask.data.soft_joint_pos_limits[rest_ids][:, jids].view(m, 2, 2, 2)  # env, peg, axis, lo/hi
        boxes = info["_boxes"][None].expand(m, 2, 2, 2).clone()  # env, peg, lo/hi, axis
        boxes[:, :, 0] = torch.maximum(boxes[:, :, 0], lim[..., 0])
        boxes[:, :, 1] = torch.minimum(boxes[:, :, 1], lim[..., 1])
        s = sample_rest_start(
            m, half_x=rest["half_x"], wall_y=rest["wall_y"], goal_y=rest["goal_y"], peg_boxes=boxes,
            keepout_centres=info["_centres"], keepout_radius=rest["keepout_radius"], mid_clear=rest["mid_clear"],
            wall_clear=rest["wall_clear"], goal_clear=rest["goal_clear"], peg_ball_clear=rest["peg_ball_clear"],
            candidates=rest["candidates"], device=dev,
        )
        ok = s["ok"]
        good = rest_ids[ok]
        fallback_ids = rest_ids[~ok]
        if len(good) > 0:
            pg = s["peg_xy"][ok]
            q = torch.stack((pg[:, 0, 0], pg[:, 0, 1], pg[:, 1, 0], pg[:, 1, 1]), -1)
            klask.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=jids, env_ids=good)
            root = ball.data.default_root_state[good].clone()
            root[:, 0:2] = s["ball_xy"][ok] + env.scene.env_origins[good, 0:2]
            root[:, 2] = BALL_Z + env.scene.env_origins[good, 2]
            root[:, 7:13] = 0.0  # at rest: no velocity, no spin
            ball.write_root_pose_to_sim(root[:, 0:7], env_ids=good)
            ball.write_root_velocity_to_sim(root[:, 7:13], env_ids=good)
            info["side"][good] = s["side"][ok]
            info["ball_xy"][good] = s["ball_xy"][ok]
            info["peg_xy"][good] = pg
            info["hist_ball"].index_add_(0, _rest_hist_index(s["ball_xy"][ok]),
                                         torch.ones(len(good), dtype=torch.long, device=dev))
            info["hist_peg"].index_add_(0, _rest_hist_index(pg.reshape(-1, 2)),
                                        torch.ones(2 * len(good), dtype=torch.long, device=dev))
            neg = int((s["side"][ok] < 0).sum())
            info["count_rest"] += len(good)
            info["count_rest_neg"] += neg
            info["count_rest_pos"] += len(good) - neg
            info["rest"][good] = True
        info["count_fallbacks"] += len(fallback_ids)
    kick_ids = torch.cat((ids[~is_rest], fallback_ids))
    if len(kick_ids) > 0:
        reset_corner_kick(env, kick_ids, **corner)
        info["rest"][kick_ids] = False
        info["side"][kick_ids] = 0.0
    info["count_starts"] += n


class StartHold:
    """env.serve_reset.hold_until_touch (v5): the ball stays at rest from the point start until its first touch.

    ``held`` (N,) bool is armed by the reset event reset_start_hold. Once per physics step the ball drag (BallDrag /
    LearnedBallDrag, before it adds the tilt force) calls update(): an env is released for good when a peg centre is
    within ``contact_dist`` of the ball centre or the ball's speed exceeds ``v_release``; held envs get no tilt force.
    With no tilt the placed ball (zero velocity and spin) stays where it is. Counters (device tensors, no sync):
    n_armed, n_release_peg, n_release_other."""

    def __init__(self, env, contact_margin: float = 0.002, v_release: float = 0.01):
        self.env = env
        n, dev = env.num_envs, env.device
        self._ball = env.scene["ball"]
        self._klask = env.scene["klask"]
        self._pegs = [self._klask.find_bodies(["Peg_1"])[0][0], self._klask.find_bodies(["Peg_2"])[0][0]]
        self.contact_dist = BALL_RADIUS + PEG_RADIUS + float(contact_margin)
        self.v_release = float(v_release)
        self.held = torch.zeros(n, dtype=torch.bool, device=dev)
        self.n_armed = torch.zeros((), dtype=torch.long, device=dev)
        self.n_release_peg = torch.zeros((), dtype=torch.long, device=dev)
        self.n_release_other = torch.zeros((), dtype=torch.long, device=dev)

    def arm(self, env_ids):
        self.held[env_ids] = True
        self.n_armed += len(env_ids)

    def update(self) -> torch.Tensor:
        org = self.env.scene.env_origins
        pos = self._ball.data.root_pos_w[:, 0:2] - org[:, 0:2]
        pegs = self._klask.data.body_pos_w[:, self._pegs, 0:2] - org[:, None, 0:2]
        near = (pegs - pos[:, None]).norm(dim=-1).min(dim=1).values < self.contact_dist
        fast = self._ball.data.root_lin_vel_w[:, 0:2].norm(dim=-1) > self.v_release
        rel = self.held & (near | fast)
        self.n_release_peg += (rel & near).sum()
        self.n_release_other += (rel & ~near).sum()
        self.held &= ~rel
        return self.held


def reset_start_hold(env, env_ids, contact_margin: float = 0.002, v_release: float = 0.01):
    """Reset event of env.serve_reset.hold_until_touch: arm the start hold of these envs (StartHold)."""
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if getattr(env, "start_hold", None) is None:
        env.start_hold = StartHold(env, contact_margin=contact_margin, v_release=v_release)
    if len(ids):
        env.start_hold.arm(ids)


def _kickoff(env, klask, env_ids, ball_func, ball_params, peg_terms):
    """The ordinary kick-off: each peg joint uniform in its range (as reset_joints_by_absolute), the old ball reset."""
    for joint_name, rng in peg_terms:
        jid = klask.find_joints([joint_name])[0]
        pos = torch.empty(len(env_ids), 1, device=env.device).uniform_(float(rng[0]), float(rng[1]))
        lim = klask.data.soft_joint_pos_limits[env_ids][:, jid, :]
        pos = pos.clamp_(lim[..., 0], lim[..., 1])
        klask.write_joint_state_to_sim(pos, torch.zeros_like(pos), joint_ids=jid, env_ids=env_ids)
    params = dict(ball_params)
    params.setdefault("asset_cfg", SceneEntityCfg("ball"))
    ball_func(env, env_ids, **params)


# ----------------------------------------------------------------------------------------------------------------------
# Ball physics
# ----------------------------------------------------------------------------------------------------------------------


def _interp(speeds: torch.Tensor, table: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear table (N, K) at x (N,), constant beyond the ends."""
    k = speeds.numel()
    idx = torch.searchsorted(speeds, x.contiguous()).clamp(1, k - 1)
    s0, s1 = speeds[idx - 1], speeds[idx]
    w = ((x - s0) / (s1 - s0)).clamp(0.0, 1.0)
    t0 = table.gather(1, (idx - 1)[:, None]).squeeze(1)
    t1 = table.gather(1, idx[:, None]).squeeze(1)
    return t0 + w * (t1 - t0)


class BallDrag:
    """Speed-dependent ball deceleration on top of PhysX, applied at every physics step (module docstring).

    Each physics step, before PhysX steps, the ball gets a horizontal force -m a v/|v| and the torque that removes the
    matching spin of a rolling ball, -(2/5) m r a (z x v/|v|), with a = max(0, scale * decel(|v|) - native(|v|)) and at
    most |v| / dt. Hooked in by wrapping the ball's write_data_to_sim (InteractiveScene calls it once per physics
    step; the external wrench is in the world frame)."""

    def __init__(self, env, speeds, decel, native, torque: bool = True):
        self.ball: RigidObject = env.scene["ball"]
        self._env = env  # env.table_tilt_acc (table_tilt.py), read every physics step; absent = no tilt
        n, dev = env.num_envs, env.device
        self.speeds = torch.as_tensor(speeds, dtype=torch.float32, device=dev)
        k = self.speeds.numel()
        if k < 2 or not bool((self.speeds[1:] > self.speeds[:-1]).all()):
            raise ValueError(f"ball_physics.decel_speeds must be >= 2 increasing speeds, got {speeds}")
        self.decel = torch.as_tensor(decel, dtype=torch.float32, device=dev).reshape(-1, k).expand(n, k).clone()
        self.native = torch.as_tensor(native, dtype=torch.float32, device=dev).reshape(-1, k).expand(n, k).clone()
        self.scale = torch.ones(n, device=dev)
        self.torque = bool(torque)
        self.dt = float(env.physics_dt)
        self.radius = BALL_RADIUS
        self.refresh_mass()
        self._force = torch.zeros(n, 1, 3, device=dev)
        self._torque = torch.zeros(n, 1, 3, device=dev)
        self._orig_write = self.ball.write_data_to_sim
        self.ball.write_data_to_sim = self._write

    def refresh_mass(self):
        self.mass = self.ball.root_physx_view.get_masses().reshape(-1).to(self.scale.device).float()

    def drag(self, speed: torch.Tensor) -> torch.Tensor:
        a = self.scale * _interp(self.speeds, self.decel, speed) - _interp(self.speeds, self.native, speed)
        a = a.clamp(min=0.0)
        hold = getattr(self, "hold", None)
        if hold is not None:  # env.ball_physics.static_hold (2026-11-18): below v_max at least a (a ball at rest stays
            a = torch.where(speed < hold[0], a.clamp(min=hold[1]), a)  # put while (5/7) g sin(tilt) < a)
        return a

    def _write(self):
        v = self.ball.data.root_lin_vel_w[:, 0:2]
        speed = v.norm(dim=-1)
        a = torch.minimum(self.drag(speed), speed / self.dt)
        d = v / speed.clamp(min=1e-6)[:, None]
        ma = self.mass * a
        self._force[:, 0, 0:2] = -ma[:, None] * d
        if self.torque:
            tq = 0.4 * self.radius * ma
            self._torque[:, 0, 0] = tq * d[:, 1]
            self._torque[:, 0, 1] = -tq * d[:, 0]
        tilt = getattr(self._env, "table_tilt_acc", None)
        if tilt is not None:  # env.table_tilt (2026-11-18): in-plane gravity on the centre, no torque (friction rolls it)
            hold = getattr(self._env, "start_hold", None)  # v5 env.serve_reset.hold_until_touch: none on a held ball
            if hold is not None:
                tilt = tilt * (~hold.update()).to(tilt.dtype)[:, None]
            self._force[:, 0, 0:2] += self.mass[:, None] * tilt
        b = self.ball
        if hasattr(b, "_external_force_b") and hasattr(b, "_use_global_wrench_frame"):
            # Isaac Lab's buffers directly: set_external_force_and_torque tests forces.any() (a GPU sync) on every call
            b._external_force_b[:] = self._force
            b._external_torque_b[:] = self._torque
            b._use_global_wrench_frame = True
            b.has_external_wrench = True
        else:  # pragma: no cover - other Isaac Lab versions
            b.set_external_force_and_torque(self._force, self._torque, is_global=True)
        self._orig_write()


def _shape_ids(asset: Articulation, body_regex: str) -> list[int]:
    """Shape indices (material rows) of the articulation bodies matching body_regex."""
    body_ids, _ = asset.find_bodies(body_regex)
    per_body = [asset._physics_sim_view.create_rigid_body_view(p).max_shapes for p in asset.root_physx_view.link_paths[0]]
    out = []
    for b in body_ids:
        start = sum(per_body[:b])
        out += list(range(start, start + per_body[b]))
    return out


def set_board_material(env, env_ids, body_regex: str, restitution=None, static_friction=None, dynamic_friction=None,
                       quantum: float = 0.005):
    """Material of the klask bodies matching body_regex for env_ids; None keeps a value. restitution / friction: scalar
    or per env. Values are rounded to ``quantum`` so the scene keeps a small set of distinct PhysX materials (as Isaac
    Lab's material buckets). Returns the restitution written (or None)."""
    klask: Articulation = env.scene["klask"]
    cache = env.__dict__.setdefault("_board_shape_ids", {})
    if body_regex not in cache:
        cache[body_regex] = _shape_ids(klask, body_regex)
    ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
    mats = klask.root_physx_view.get_material_properties()
    q = float(quantum)

    def _q(v):
        v = torch.as_tensor(v, dtype=torch.float32).cpu().expand(len(ids))
        return (torch.round(v / q) * q).clamp(min=0.0)

    out = None
    for col, val in ((0, static_friction), (1, dynamic_friction), (2, restitution)):
        if val is None:
            continue
        v = _q(val)
        if col == 2:
            v = v.clamp(max=1.0)
            out = v
        for s in cache[body_regex]:
            mats[ids, s, col] = v
    klask.root_physx_view.set_material_properties(mats, ids)
    return out


def set_wall_material(env, env_ids, restitution, static_friction: float, dynamic_friction: float, quantum: float = 0.005):
    """Wall_* material for env_ids (restitution scalar or per env)."""
    return set_board_material(env, env_ids, "Wall_.*", restitution, static_friction, dynamic_friction, quantum)


BALL_MODELS = ("drag_curve", "slide_roll")


def _startup_klask_materials(env) -> torch.Tensor:
    """The klask shapes' materials as the env built them (after the startup material events), cached on the first call
    so later per-game writes never compound."""
    if not hasattr(env, "_klask_mat0"):
        env._klask_mat0 = env.scene["klask"].root_physx_view.get_material_properties().clone()
    return env._klask_mat0


def ball_material(env, env_ids) -> torch.Tensor:
    """(n, 3) static friction, dynamic friction, restitution of the ball's (first) shape for env_ids."""
    ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
    return env.scene["ball"].root_physx_view.get_material_properties()[ids, 0, :].clone()


def set_ball_restitution(env, env_ids, value: float):
    """The ball's material restitution for env_ids. Caution: a write through the tensor API resets the material's
    combine mode to PhysX's default (average); the peg_restitution scheme never calls this."""
    ball: RigidObject = env.scene["ball"]
    ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
    mats = ball.root_physx_view.get_material_properties()
    mats[ids, :, 2] = float(value)
    ball.root_physx_view.set_material_properties(mats, ids)


def set_sliding_friction(env, env_ids, mu, static_ratio: float = 1.5, restitution=None):
    """Ground material for env_ids such that the ball-board friction PhysX uses (the average of the ball's and the
    Ground's) is ``mu`` dynamic and ``static_ratio * mu`` static (mu scalar or per env). Returns the combined dynamic
    friction actually written (after rounding and the >= 0 clamp)."""
    ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
    mu = torch.as_tensor(mu, dtype=torch.float32).cpu().expand(len(ids))
    bm = ball_material(env, ids)
    g_dyn = (2 * mu - bm[:, 1]).clamp(min=0.0)
    g_sta = (2 * mu * float(static_ratio) - bm[:, 0]).clamp(min=0.0)
    set_board_material(env, ids, "Ground", restitution, g_sta, g_dyn, quantum=0.0025)
    g = env.scene["klask"].root_physx_view.get_material_properties()[ids][:, _shape_ids(env.scene["klask"], "Ground")[0], 1]
    return 0.5 * (g + bm[:, 1])


def set_peg_restitution(env, env_ids, e_peg1, e_peg2):
    """Peg_1 / Peg_2 material restitution for env_ids (scalars or per env). With ``peg_restitution`` on (the ball's
    combine mode "min", its restitution 1.0) this IS the ball-peg restitution."""
    a = set_board_material(env, env_ids, "Peg_1", e_peg1, None, None)
    b = set_board_material(env, env_ids, "Peg_2", e_peg2, None, None)
    return a, b


def install_rolling_drag(env, rolling_decel: float) -> "BallDrag":
    """The slide_roll model's rolling resistance: a BallDrag with a flat table (``rolling_decel`` at every speed, nothing
    subtracted) and the matching torque. Per-env values: drag.decel[ids] = value (the table is flat), drag.scale."""
    b = float(rolling_decel)
    env.ball_drag = BallDrag(env, [0.0, 100.0], [b, b], [0.0, 0.0], torque=True)
    return env.ball_drag


# ----------------------------------------------------------------------------------------------------------------------
# Learned ball model (s2r12n, 2026-10-31; sysid_study README "Learned ball model vs physics" and "... inside Isaac")
# ----------------------------------------------------------------------------------------------------------------------
# Ball-centre limits of the simulated board (wall faces x +-0.16, y -0.2089 / +0.2151 minus the 7 mm radius): the same
# limits the 2D model N was trained with (sysid_level1/segment.py SIM_X / SIM_Y).
LEARNED_X = (-0.153, 0.153)
LEARNED_Y = (-0.2019, 0.2081)
LEARNED_A_MAX = 3.0  # N's bound of the free-motion acceleration [m/s^2]


def load_learned_ball(path: str) -> dict:
    """The frozen model N (data/ball_net/frozen_models.pt of the sysid study): two MLPs and N's own physics values.

    Returns {"N": state dict, "width", "e", "mu_w", "mu_s", "b", "spin0", "r_e"} (physics as N used them: e and mu_w are
    the COMBINED ball-wall restitution / friction, mu_s the combined ball-board sliding friction, b the rolling
    resistance in m/s^2)."""
    import torch.nn.functional as F

    blob = torch.load(path, map_location="cpu")
    sd = {k: v.detach().clone() for k, v in blob["N"].items()}
    out = {"N": sd, "width": int(sd["fnet.0.weight"].shape[0]), "path": str(path)}
    out["r_e"] = float(sd["phys.r_e"])
    out["e"] = float(torch.sigmoid(sd["phys.r_e"]))
    out["mu_w"] = float(F.softplus(sd["phys.r_mw"]))
    out["mu_s"] = float(F.softplus(sd["phys.r_ms"]))
    out["b"] = float(F.softplus(sd["phys.r_b"]))
    out["spin0"] = float(sd["phys.r_sp"].clamp(0.0, 1.0))
    return out


def _learned_mlp(sd: dict, prefix: str, device) -> torch.nn.Module:
    w = sd[f"{prefix}.0.weight"]
    net = torch.nn.Sequential(torch.nn.Linear(w.shape[1], w.shape[0]), torch.nn.SiLU(),
                              torch.nn.Linear(w.shape[0], w.shape[0]), torch.nn.SiLU(),
                              torch.nn.Linear(w.shape[0], sd[f"{prefix}.4.weight"].shape[0]))
    net.load_state_dict({k[len(prefix) + 1:]: v.float() for k, v in sd.items() if k.startswith(prefix + ".")})
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(device).eval()


class LearnedBallDrag(BallDrag):
    """BallDrag (flat rolling resistance of the slide_roll model) plus the frozen learned corrections of model N.

    N was trained on top of a 2D slide/roll simulator P (sysid_study data/ball_net/ballsim.py): sliding friction until
    the ball rolls, a rolling resistance acting on speed and spin alike, and at a wall an impulse model (normal velocity
    x -e; a Coulomb friction impulse at the contact point, which sits at the ball centre's height, acting on the
    tangential contact velocity v_t + R w_z and on the vertical one -u_n, where u = R omega x z is the 'rolling
    velocity' of the spin). Isaac's own slide/roll physics matches P in free motion (fit bags: <= 1.6 mm apart at 0.5 s
    without a wall) but not at walls (10 mm on average after a bounce), so here:
      (a) free motion: each physics step N's free-motion MLP gives an acceleration (along / across the velocity; inputs
          vx, vy, speed, the speed at the last event, the time since it, and whether it was a wall bounce), applied as a
          force m a on the centre plus the torque that changes the rolling velocity by the same a (as BallDrag), so a
          rolling ball keeps rolling. Off while the ball touches a peg or is off the board (in a goal).
      (b) wall bounces: N's whole bounce map (P's impulse model + N's bounce MLP) replaces PhysX's outcome. A bounce is
          detected one physics step after it: the ball centre within ``wall_tol`` of a wall limit, its velocity
          INTO that wall before the step (kept from the previous step) > ``v_min`` and after PhysX's step less than
          half of it. The outgoing linear and angular velocity are computed from the kept pre-bounce state (velocity
          and spin) and written with write_root_velocity_to_sim for those envs only (vertical velocity 0: P has no
          hop). Corner hits: side wall first, then end wall (as P).
      Events (the MLP's clock): an env reset, a peg contact (ball centre within ``peg_contact_dist`` of a peg centre;
      the timer stays at 0 while touching) and a wall bounce. In N's data the clock started at the segment start,
      which is >= 50 ms after the last peg contact (median ~90 ms); here it restarts at the contact itself. N's time
      dependence is weak (sysid README), so this is accepted and documented.
    Per-env restitution offset ``e_offset`` (training: the per-game wall restitution draw minus its nominal, so the
    configured spread survives the bounce override). Rolling resistance per env as BallDrag (decel x scale)."""

    def __init__(self, env, rolling_decel: float, model: dict, peg_contact_dist: float = BALL_RADIUS + PEG_RADIUS + 0.003,
                 wall_tol: float = 0.005, v_min: float = 0.02, z_tol: float = 0.004, free_motion: bool = True,
                 bounce: bool = True):
        b = float(rolling_decel)
        super().__init__(env, [0.0, 100.0], [b, b], [0.0, 0.0], torque=True)
        dev = env.device
        n = env.num_envs
        self.env = env
        self.model = model
        self.fnet = _learned_mlp(model["N"], "fnet", dev)
        self.bnet = _learned_mlp(model["N"], "bnet", dev)
        self.r_e, self.e_phys, self.mu_w = float(model["r_e"]), float(model["e"]), float(model["mu_w"])
        self.peg_contact_dist, self.wall_tol, self.v_min, self.z_tol = float(peg_contact_dist), float(wall_tol), float(v_min), float(z_tol)
        self.free_motion, self.bounce = bool(free_motion), bool(bounce)
        self.prev_v = torch.zeros(n, 3, device=dev)
        self.prev_w = torch.zeros(n, 3, device=dev)
        self.ev_speed = torch.zeros(n, device=dev)
        self.tau = torch.zeros(n, device=dev)
        self.ev_b = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.e_offset = torch.zeros(n, device=dev)
        klask = env.scene["klask"]
        self._pegs = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
        self._klask = klask
        self.stats = {"bounces": 0, "bounces_side": 0, "bounces_end": 0, "peg_steps": 0, "steps": 0, "learned_s": 0.0}
        # Ball-centre wall limits for the bounce detection; env.board_geometry (board_geometry.py) sets the moved ones.
        self.lim_x = LEARNED_X
        self.lim_y = tuple(getattr(env, "board_ball_y_limits", LEARNED_Y))
        self.timing = False
        self.log_bounces = None  # set to a list to record (env, side, v_in(2), v_out(2)) per bounce (tests)

    def reset_learned(self, env_ids):
        """Called at env resets: restart the clock; the next step only reads the state (no bounce detection)."""
        ids = torch.as_tensor(env_ids, device=self.tau.device, dtype=torch.long)
        self.fresh[ids] = True
        self.tau[ids] = 0.0
        self.ev_b[ids] = 0.0

    # --- N's wall bounce (the 2D impulse model + N's bounce MLP), for one wall axis -----------------------------------
    def _bounce(self, v2, u2, w, hi, ax, side):
        """v2, u2: (k, 2) velocity / rolling velocity, w: (k,) side spin R omega_z, hi: (k,) wall at the + limit,
        ax: 0 (side walls) or 1 (end walls). Returns the outgoing v2, u2, w."""
        o = 1 - ax
        ns = torch.where(hi, 1.0, -1.0)
        tsgn = ns if ax == 0 else -ns  # t = z x n
        vn, vt = ns * v2[:, ax], tsgn * v2[:, o]
        un, ut = ns * u2[:, ax], tsgn * u2[:, o]
        e, mu_w = self.e_phys, self.mu_w
        Jt = -(vt + w) / 3.5
        Jz = un / 3.5
        Jn = torch.sqrt(Jt ** 2 + Jz ** 2 + 1e-18)
        k = torch.clamp(mu_w * (1 + e) * vn.clamp_min(0) / Jn, max=1.0)
        Jt, Jz = Jt * k, Jz * k
        vt2 = vt + Jt
        w2 = w + 2.5 * Jt
        un2 = un - 2.5 * Jz
        ut2 = ut
        vin = torch.sqrt(vn ** 2 + vt ** 2 + 1e-18)
        sg = torch.tanh(vt / 0.01)
        c = self.bnet(torch.stack([vn, vt.abs(), torch.full_like(vn, side)], -1))
        return vn, vt, un2, ut2, w2, vt2, vin, sg, c, ns, tsgn, o

    def _write(self):
        b = self.ball
        env = self.env
        t0 = time.perf_counter() if self.timing else 0.0
        org = env.scene.env_origins
        pos = b.data.root_pos_w - org
        v3 = b.data.root_lin_vel_w.clone()
        w3 = b.data.root_ang_vel_w.clone()
        R = self.radius
        on_board = (pos[:, 2] - BALL_Z).abs() < self.z_tol
        pegs = self._klask.data.body_pos_w[:, self._pegs, 0:2] - org[:, None, 0:2]
        dpeg = (pegs - pos[:, None, 0:2]).norm(dim=-1).min(dim=1).values
        contact = dpeg < self.peg_contact_dist
        fresh = self.fresh.clone()
        new_v, new_w = v3, w3
        if self.bounce:
            cand = on_board & ~contact & ~fresh
            v2 = self.prev_v[:, 0:2].clone()
            pw = self.prev_w
            u2 = R * torch.stack([pw[:, 1], -pw[:, 0]], -1)
            wz = R * pw[:, 2]
            any_hit = torch.zeros_like(cand)
            for ax, lim, side in ((0, self.lim_x, 1.0), (1, self.lim_y, 0.0)):
                p = pos[:, ax]
                hi = p > lim[1] - self.wall_tol
                lo = p < lim[0] + self.wall_tol
                ns = torch.where(hi, 1.0, -1.0)
                vn_prev = ns * self.prev_v[:, ax]
                vn_now = ns * v3[:, ax]
                hit = cand & (hi | lo) & (vn_prev > self.v_min) & (vn_now < 0.5 * vn_prev)
                if not bool(hit.any()):
                    continue
                vn, vt, un2, ut2, w2, vt2, vin, sg, c, nsv, tsgn, o = self._bounce(v2, u2, wz, hi, ax, side)
                ratio = (torch.sigmoid(self.r_e + c[:, 0]) + self.e_offset).clamp(0.0, 1.0)
                vn2 = -ratio * vn
                vta = vt.abs()
                vb = torch.maximum(vta, vt2.abs())
                vt2 = torch.maximum(torch.minimum(vt2 + sg * vta * 0.5 * torch.tanh(c[:, 1]), vb), -vb)
                un2 = un2 - vin * 0.5 * torch.tanh(c[:, 2])
                ut2 = ut2 + sg * vin * 0.5 * torch.tanh(c[:, 3])
                va, vo = nsv * vn2, tsgn * vt2
                ua, uo = nsv * un2, tsgn * ut2
                h = hit[:, None]
                if ax == 0:
                    v2 = torch.where(h, torch.stack([va, vo], -1), v2)
                    u2 = torch.where(h, torch.stack([ua, uo], -1), u2)
                else:
                    v2 = torch.where(h, torch.stack([vo, va], -1), v2)
                    u2 = torch.where(h, torch.stack([uo, ua], -1), u2)
                wz = torch.where(hit, w2, wz)
                any_hit = any_hit | hit
                nh = int(hit.sum())
                self.stats["bounces"] += nh
                self.stats["bounces_side" if ax == 0 else "bounces_end"] += nh
                if self.log_bounces is not None:
                    for i in torch.nonzero(hit).flatten().tolist():
                        self.log_bounces.append((i, ax, self.prev_v[i, 0:2].tolist(), v2[i].tolist(), v3[i, 0:2].tolist()))
            if bool(any_hit.any()):
                ids = torch.nonzero(any_hit).flatten()
                vel = torch.zeros(len(ids), 6, device=v3.device)
                vel[:, 0:2] = v2[ids]
                vel[:, 3] = -u2[ids, 1] / R
                vel[:, 4] = u2[ids, 0] / R
                vel[:, 5] = wz[ids] / R
                b.write_root_velocity_to_sim(vel, env_ids=ids)
                new_v = v3.clone(); new_w = w3.clone()
                new_v[ids] = vel[:, 0:3]
                new_w[ids] = vel[:, 3:6]
                sp = vel[:, 0:2].norm(dim=-1)
                self.ev_speed[ids] = sp
                self.tau[ids] = 0.0
                self.ev_b[ids] = 1.0
        vxy = new_v[:, 0:2]
        speed = vxy.norm(dim=-1)
        d = vxy / speed.clamp(min=1e-6)[:, None]
        # events: peg contact / reset restart the clock
        restart = contact | fresh
        self.ev_speed = torch.where(restart, speed, self.ev_speed)
        self.tau = torch.where(restart, torch.zeros_like(self.tau), self.tau)
        self.ev_b = torch.where(restart, torch.zeros_like(self.ev_b), self.ev_b)
        # rolling resistance (BallDrag)
        a = torch.minimum(self.drag(speed), speed / self.dt)
        ma = self.mass * a
        fx, fy = -ma * d[:, 0], -ma * d[:, 1]
        tq = 0.4 * self.radius * ma
        tx, ty = tq * d[:, 1], -tq * d[:, 0]
        # learned free-motion acceleration (force + matching torque: the rolling velocity changes by the same a)
        if self.free_motion:
            x = torch.stack([vxy[:, 0], vxy[:, 1], speed, self.ev_speed, self.tau, self.ev_b], -1)
            al = LEARNED_A_MAX * torch.tanh(self.fnet(x) / LEARNED_A_MAX) * (speed / 0.05).clamp(max=1.0)[:, None]
            al = al * (on_board & ~contact)[:, None].float()
            ax_ = al[:, 0] * d[:, 0] - al[:, 1] * d[:, 1]
            ay_ = al[:, 0] * d[:, 1] + al[:, 1] * d[:, 0]
            fx = fx + self.mass * ax_
            fy = fy + self.mass * ay_
            tx = tx - 0.4 * self.radius * self.mass * ay_
            ty = ty + 0.4 * self.radius * self.mass * ax_
        tilt = getattr(self.env, "table_tilt_acc", None)
        if tilt is not None:  # env.table_tilt (2026-11-18): in-plane gravity on the centre, no torque (friction rolls it)
            hold = getattr(self.env, "start_hold", None)  # v5 env.serve_reset.hold_until_touch: none on a held ball
            if hold is not None:
                tilt = tilt * (~hold.update()).to(tilt.dtype)[:, None]
            fx = fx + self.mass * tilt[:, 0]
            fy = fy + self.mass * tilt[:, 1]
        self._force[:, 0, 0] = fx
        self._force[:, 0, 1] = fy
        self._torque[:, 0, 0] = tx
        self._torque[:, 0, 1] = ty
        self.tau = self.tau + self.dt
        self.prev_v = new_v.clone()
        self.prev_w = new_w.clone()
        self.fresh[:] = False
        self.stats["peg_steps"] += int(contact.sum())
        self.stats["steps"] += 1
        if self.timing:
            self.stats["learned_s"] += time.perf_counter() - t0
        if hasattr(b, "_external_force_b") and hasattr(b, "_use_global_wrench_frame"):
            b._external_force_b[:] = self._force
            b._external_torque_b[:] = self._torque
            b._use_global_wrench_frame = True
            b.has_external_wrench = True
        else:  # pragma: no cover - other Isaac Lab versions
            b.set_external_force_and_torque(self._force, self._torque, is_global=True)
        self._orig_write()


class PegRestitutionRescale:
    """Speed-dependent ball-peg restitution (env.ball_physics.peg_restitution_speed, module docstring).

    Each physics step, before PhysX steps (hooked into the ball's write_data_to_sim INSIDE the ball drag, so the drag's
    forces are computed first): for each peg, a contact resolved in the last physics step is detected from the kept
    pre-step state: the ball centre within ``contact_dist`` of the peg centre, the normal relative velocity (ball minus
    the peg's PRE-step velocity, along n = ball - peg) approaching faster than ``v_min`` before the step and more than
    halved by it. The ball's velocity along n relative to that peg velocity becomes e(w) * w (w = approach speed); its
    tangential velocity and spin stay as PhysX left them. The peg's pre-contact velocity is the frame of the rig
    measurement (the peg's smooth motion, not its recoil). Written with write_root_velocity_to_sim for those envs only.
    """

    def __init__(self, env, e_hi: float, e_lo: float, w0: float, w1: float, factor=(1.0, 1.0), v_min: float = 0.05,
                 contact_dist: float = BALL_RADIUS + PEG_RADIUS + 0.003, z_tol: float = 0.004):
        if not (0.0 <= e_lo <= 1.0 and 0.0 <= e_hi <= 1.0 and 0.0 <= w0 < w1 and 0.0 < factor[0] <= factor[1]):
            raise ValueError(f"env.ball_physics.peg_restitution_speed: bad e_hi {e_hi}, e_lo {e_lo}, w0 {w0}, w1 {w1}, "
                             f"factor {factor}")
        self.env = env
        self.ball: RigidObject = env.scene["ball"]
        klask = env.scene["klask"]
        self._klask = klask
        self._pegs = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
        n, dev = env.num_envs, env.device
        self.e_hi, self.e_lo, self.w0, self.w1 = float(e_hi), float(e_lo), float(w0), float(w1)
        self.f_range = (float(factor[0]), float(factor[1]))
        self.v_min, self.contact_dist, self.z_tol = float(v_min), float(contact_dist), float(z_tol)
        self.factor = torch.ones(n, 2, device=dev)
        self.prev_vb = torch.zeros(n, 2, device=dev)
        self.prev_vp = torch.zeros(n, 2, 2, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.stats = {"hits": 0, "steps": 0}
        self.log = None  # set to a list to record (env, peg, w, e, un_physx) per rescale (tests)
        self._orig_write = self.ball.write_data_to_sim
        self.ball.write_data_to_sim = self._write

    def e_of(self, w: torch.Tensor) -> torch.Tensor:
        s = ((w - self.w0) / (self.w1 - self.w0)).clamp(0.0, 1.0)
        return self.e_hi + (self.e_lo - self.e_hi) * s

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.factor.device, dtype=torch.long)
        lo, hi = self.f_range
        self.factor[ids] = lo + (hi - lo) * torch.rand(len(ids), 2, device=self.factor.device)
        self.fresh[ids] = True

    def _write(self):
        b = self.ball
        org = self.env.scene.env_origins
        pos = b.data.root_pos_w - org
        vb = b.data.root_lin_vel_w[:, 0:2]
        pp = self._klask.data.body_pos_w[:, self._pegs, 0:2] - org[:, None, 0:2]
        vp = self._klask.data.body_lin_vel_w[:, self._pegs, 0:2]
        live = ((pos[:, 2] - BALL_Z).abs() < self.z_tol) & ~self.fresh
        new_vb = vb.clone()
        hit_any = torch.zeros_like(live)
        for k in range(2):
            rel = pos[:, 0:2] - pp[:, k]
            d = rel.norm(dim=-1)
            nrm = rel / d.clamp(min=1e-9)[:, None]
            un_prev = ((self.prev_vb - self.prev_vp[:, k]) * nrm).sum(-1)
            un_now = ((new_vb - self.prev_vp[:, k]) * nrm).sum(-1)
            hit = live & (d < self.contact_dist) & (un_prev < -self.v_min) & (un_now > 0.5 * un_prev)
            w = -un_prev
            e = (self.e_of(w) * self.factor[:, k]).clamp(0.0, 1.0)
            new_vb = torch.where(hit[:, None], new_vb + (e * w - un_now)[:, None] * nrm, new_vb)
            hit_any = hit_any | hit
            if self.log is not None:
                for i in torch.nonzero(hit).flatten().tolist():
                    self.log.append((i, k, float(w[i]), float(e[i]), float(un_now[i])))
        if bool(hit_any.any()):
            ids = torch.nonzero(hit_any).flatten()
            vel = torch.cat([b.data.root_lin_vel_w[ids], b.data.root_ang_vel_w[ids]], dim=-1).clone()
            vel[:, 0:2] = new_vb[ids]
            b.write_root_velocity_to_sim(vel, env_ids=ids)
            self.stats["hits"] += int(len(ids))
        self.stats["steps"] += 1
        self.prev_vb = new_vb.clone()
        self.prev_vp = vp.clone()
        self.fresh[:] = False
        self._orig_write()


def _peg_scheme_materials(env, ids, ball_restitution_nominal: float):
    """peg_restitution on: the ball has restitution 1.0 and combine mode "min", so each ball contact takes the other
    body's restitution. Give every non-peg klask shape the value the old average gave, (e_ball + e_shape) / 2, from the
    startup materials (the walls are written by set_wall_material afterwards)."""
    klask: Articulation = env.scene["klask"]
    mat0 = _startup_klask_materials(env)
    peg_shapes = set(_shape_ids(klask, "Peg_.*"))
    idc = torch.as_tensor(ids, dtype=torch.long).cpu()
    mats = klask.root_physx_view.get_material_properties()
    for s in range(mats.shape[1]):
        if s in peg_shapes:
            continue
        mats[idc, s, 2] = 0.5 * (float(ball_restitution_nominal) + mat0[idc, s, 2])
    klask.root_physx_view.set_material_properties(mats, idc)


def reset_ball_physics(
    env,
    env_ids: torch.Tensor,
    wall_restitution: float | None,
    wall_restitution_spread: float,
    wall_static_friction: float,
    wall_dynamic_friction: float,
    decel_speeds: list | None,
    decel: list | None,
    native_decel: list | None,
    decel_spread: float,
    drag_torque: bool = True,
    ball_model: str = "drag_curve",
    sliding_friction: float | None = None,
    sliding_friction_spread: float = 0.0,
    sliding_static_ratio: float = 1.5,
    rolling_decel: float | None = None,
    rolling_decel_spread: float = 0.0,
    peg_restitution: tuple | None = None,
    ball_restitution_nominal: float = 0.8,
    learned: dict | None = None,
    static_hold: tuple | None = None,
    peg_rescale: dict | None = None,
    peg_friction: tuple | None = None,
):
    """Per-game ball physics (env.ball_physics): Wall_* restitution U(wall_restitution +- spread) and friction; for
    ball_model drag_curve the drag's scale U(1 +- decel_spread), for slide_roll the sliding friction and the rolling
    resistance with their spreads; with peg_restitution the ball-peg restitution U(lo, hi) per peg. Installs the drag
    on the first call (the env's first reset). ``wall_restitution`` is always the Wall_* material value under PhysX's
    default averaging with a ball of ``ball_restitution_nominal`` (what the fit used); with peg_restitution on, the
    value written is that average, so the wall bounce does not change."""
    dev = env.device
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    n = len(ids)
    if n == 0:
        return
    if ball_model not in BALL_MODELS:
        raise ValueError(f"env.ball_physics.ball_model must be one of {BALL_MODELS}, got {ball_model!r}")
    if peg_rescale is not None and getattr(env, "peg_rescale", None) is None:
        # env.ball_physics.peg_restitution_speed (2026-11-18): installed before the drag so its hook runs inside it
        env.peg_rescale = PegRestitutionRescale(env, **peg_rescale)
    if getattr(env, "ball_drag", None) is None:
        if ball_model == "drag_curve" and decel is not None:
            env.ball_drag = BallDrag(env, decel_speeds, decel, native_decel, torque=drag_torque)
        elif ball_model == "slide_roll" and rolling_decel is not None:
            if learned is not None:  # s2r12n: the learned ball model N on top of slide/roll (LearnedBallDrag)
                env.ball_drag = LearnedBallDrag(env, rolling_decel, load_learned_ball(learned["path"]),
                                                **{k: learned[k] for k in ("peg_contact_dist", "wall_tol", "v_min",
                                                                            "free_motion", "bounce") if k in learned})
            else:
                install_rolling_drag(env, rolling_decel)
    if static_hold is not None and getattr(env, "ball_drag", None) is not None and getattr(env.ball_drag, "hold", None) is None:
        env.ball_drag.hold = (float(static_hold[0]), float(static_hold[1]))  # env.ball_physics.static_hold
    if not hasattr(env, "ball_physics_info"):
        N = env.num_envs
        env.ball_physics_info = {
            "wall_restitution": torch.zeros(N, device=dev),
            "decel_scale": torch.ones(N, device=dev),
            "wall_bounce_restitution": torch.zeros(N, device=dev),
            "sliding_friction": torch.zeros(N, device=dev),
            "rolling_decel": torch.zeros(N, device=dev),
            "peg_restitution": torch.zeros(N, 2, device=dev),
        }
    info = env.ball_physics_info
    e_b = float(ball_restitution_nominal)
    if peg_restitution is not None:
        # The ball's material comes from the spawn (apply_sim_fidelity_cfg: restitution 1.0, combine mode "min"). It is
        # NOT re-written here: a write through the PhysX tensor API loses the combine mode (CPU test 2026-10-30: the
        # ball-peg restitution fell back to the average). Something else writing it (material DR) would break the scheme.
        e_ball = ball_material(env, ids)[:, 2]
        if not bool(torch.all(e_ball > 0.999)):
            raise ValueError("env.ball_physics.peg_restitution: the ball's restitution must stay 1.0 (combine mode 'min' "
                             f"from the spawn); found {e_ball.unique().tolist()} - is ball material randomisation on?")
        _peg_scheme_materials(env, ids, e_b)
        lo, hi = float(peg_restitution[0]), float(peg_restitution[1])
        e1 = lo + torch.rand(n) * (hi - lo)
        e2 = lo + torch.rand(n) * (hi - lo)
        a, b = set_peg_restitution(env, ids, e1, e2)
        info["peg_restitution"][ids] = torch.stack((a, b), dim=-1).to(dev)
    if peg_rescale is not None:
        env.peg_rescale.reset(ids)
    if peg_friction is not None:
        # env.ball_physics.peg_friction (2026-11-18): Peg_* friction so that the averaged ball-peg value is the target
        bm = ball_material(env, ids)
        mu_d, ratio = float(peg_friction[0]), float(peg_friction[1])
        pd = (2.0 * mu_d - bm[:, 1]).clamp(min=0.0)
        ps = (2.0 * mu_d * ratio - bm[:, 0]).clamp(min=0.0)
        for body in ("Peg_1", "Peg_2"):
            set_board_material(env, ids, body, None, ps, pd, quantum=0.0025)
    if wall_restitution is not None:
        e = float(wall_restitution) + (2 * torch.rand(n, device=dev) - 1) * float(wall_restitution_spread)
        written = set_wall_material(env, ids, 0.5 * (e_b + e) if peg_restitution is not None else e,
                                    wall_static_friction, wall_dynamic_friction)
        info["wall_restitution"][ids] = (2 * written - e_b).to(dev) if peg_restitution is not None else written.to(dev)
        info["wall_bounce_restitution"][ids] = (written if peg_restitution is not None else 0.5 * (e_b + written)).to(dev)
    if ball_model == "slide_roll" and sliding_friction is not None:
        mu = float(sliding_friction) * (1.0 + (2 * torch.rand(n) - 1) * float(sliding_friction_spread))
        info["sliding_friction"][ids] = set_sliding_friction(env, ids, mu, sliding_static_ratio).to(dev)
    drag = getattr(env, "ball_drag", None)
    if drag is not None:
        if ball_model == "slide_roll":
            s = 1.0 + (2 * torch.rand(n, device=dev) - 1) * float(rolling_decel_spread)
            info["rolling_decel"][ids] = s * float(rolling_decel)
        else:
            s = 1.0 + (2 * torch.rand(n, device=dev) - 1) * float(decel_spread)
        drag.scale[ids] = s
        drag.refresh_mass()
        info["decel_scale"][ids] = s
    if isinstance(drag, LearnedBallDrag):
        # the per-game wall restitution draw survives N's bounce override as an offset to N's restitution
        if wall_restitution is not None:
            drag.e_offset[ids] = info["wall_bounce_restitution"][ids] - float(learned["e_nominal"])
        drag.reset_learned(ids)


# ----------------------------------------------------------------------------------------------------------------------
# Config hook
# ----------------------------------------------------------------------------------------------------------------------

_PEG_EVENTS = ("reset_x_position_peg_1", "reset_y_position_peg_1", "reset_x_position_peg_2", "reset_y_position_peg_2")


def apply_sim_fidelity_cfg(env_cfg, env_config, goal_y: float = 0.17) -> list[str]:
    """Set the event terms for env.serve_reset and env.ball_physics (both off when absent or enable false).

    Call after the ball reset event is final (ball_reset_position_*, ball_reset_min_abs_y) and before gym.make.
    goal_y: the goal-hole y the env uses (env.goal_hole_y in training; the evaluation env keeps 0.17).
    Returns printable notes (also printed)."""
    notes = []
    sr = _block(env_config, "serve_reset")
    if sr is not None:
        ev = env_cfg.events
        ball_term = ev.reset_ball_position
        pegs = []
        for name in _PEG_EVENTS:
            term = getattr(ev, name, None)
            if term is None:
                raise ValueError(f"env.serve_reset: peg reset event {name} missing")
            pegs.append((term.params["asset_cfg"].joint_names[0], tuple(term.params["position_range"])))
            setattr(ev, name, None)
        ball_params = {k: v for k, v in ball_term.params.items() if k != "asset_cfg"}
        geom = dict(sr.get("geometry", {}) or {})
        params = {
            "kickoff_ball_func": ball_term.func,
            "kickoff_ball_params": ball_params,
            "kickoff_pegs": pegs,
            "p_serve": float(sr.get("p_serve", 1.0)),
            "p_peg_near": float(sr.get("p_peg_near", 0.5)),
            "peg_near_dist": tuple(float(v) for v in sr.get("peg_near_dist", (0.04, 0.06))),
            "peg_near_spread_deg": float(sr.get("peg_near_spread_deg", 60.0)),
            "category_weights": tuple(float(v) for v in sr.get("category_weights", (11, 13, 6, 12))),
            "wall_dist_median": float(sr.get("wall_dist_median", 0.025)),
            "wall_dist_sigma": float(sr.get("wall_dist_sigma", 1.4)),
            "near_wall_max": float(sr.get("near_wall_max", 0.05)),
            "min_abs_y": float(sr.get("min_abs_y", ball_params.get("min_abs_y", 0.03))),
            "goal_y": float(goal_y),
        }
        for key in ("half_x", "half_y_pos", "half_y_neg"):
            if key in geom:
                params[key] = float(geom[key])
        mode = str(sr.get("mode", "mixed"))
        if mode == "corner_kick":
            ev.reset_player_velocity = None  # no old push toward the ball on any corner start
            corner = dict(sr.get("corner", {}) or {})
            ev.reset_ball_position = EventTerm(func=reset_corner_kick, mode="reset", params=corner)
            notes.append("Corner kick EVERY reset (including first): random left/right own-corner pegs, "
                         "random serving half, ball at rest at white corner arc midpoint (45 degrees)")
        elif mode == "mixed_rest":  # v5 (2026-11-19): random rest starts on rest.p of the point starts, else corner kick
            ev.reset_player_velocity = None  # as corner_kick: no old push toward the ball
            corner = dict(sr.get("corner", {}) or {})
            rest = rest_start_params(sr.get("rest"), env_config, goal_y)
            ev.reset_ball_position = EventTerm(func=reset_mixed_rest, mode="reset",
                                               params={"corner": corner, "rest": rest})
            notes.append(
                f"Random rest starts (mixed_rest) on {rest['p']:.0%} of the point starts (including the first): ball at "
                f"rest in a random half, |y| >= {rest['mid_clear']} m, >= {rest['wall_clear']} m from the walls (side "
                f"+-{rest['half_x']}, ends {rest['wall_y']}), >= {rest['goal_clear']} m from the hole centres "
                f"(0, -+{rest['goal_y']}); pegs uniform in their own boxes x {rest['peg_box_x']}, y {rest['peg_box_y']} "
                f"(own frame) within the joint limits, outside the keep-out r {rest['keepout_radius']} at "
                f"{rest['keepout_center']} (own frame), >= {rest['peg_ball_clear']} m from the ball. The other "
                f"{1 - rest['p']:.0%}: corner kick {corner}")
        elif mode == "mixed":
            ev.reset_ball_position = EventTerm(func=reset_serve, mode="reset", params=params)
        else:
            raise ValueError(f"Unknown env.serve_reset.mode {mode!r}")
        if bool(sr.get("hold_until_touch", False)):  # v5 (2026-11-19): the ball stays at rest until its first touch
            hp = {"contact_margin": float(sr.get("hold_contact_margin", 0.002)),
                  "v_release": float(sr.get("hold_v_release", 0.01))}
            ev.start_hold = EventTerm(func=reset_start_hold, mode="reset", params=hp)
            notes.append(f"Start hold (hold_until_touch): from every point start the ball stays at rest whatever the "
                         f"tilt (no tilt force) until a peg centre is within ball r + peg r + {hp['contact_margin']} m "
                         f"or it moves faster than {hp['v_release']} m/s; then the normal physics and tilt")
        notes.append(
            f"Serve setup mode={mode}; mixed-mode parameters (inactive in corner_kick): pegs stay where the point ended, ball at rest from placement "
            f"distribution (corner/side/end/open {params['category_weights']}, wall distance median "
            f"{params['wall_dist_median']} m), server's peg 4-6 cm from the ball on {params['p_peg_near']:.0%} of serves, "
            f"serves on {params['p_serve']:.0%} of resets after the first (goal y {goal_y})"
        )
    bp = _block(env_config, "ball_physics")
    if bp is not None:
        model = str(bp.get("ball_model", "drag_curve"))
        if model not in BALL_MODELS:
            raise ValueError(f"env.ball_physics.ball_model must be one of {BALL_MODELS}, got {model!r}")
        drag = bp.get("decel") if model == "drag_curve" else None
        if model == "slide_roll":
            if bp.get("decel") is not None:
                raise ValueError("env.ball_physics: the decel table belongs to ball_model drag_curve; slide_roll uses "
                                 "sliding_friction and rolling_decel")
            for key in ("sliding_friction", "rolling_decel"):
                if bp.get(key) is None:
                    raise ValueError(f"env.ball_physics.ball_model slide_roll needs {key}")
        peg_e = bp.get("peg_restitution")
        if peg_e is not None:
            peg_e = tuple(float(v) for v in peg_e)
            if len(peg_e) != 2 or not 0.0 <= peg_e[0] <= peg_e[1] <= 1.0:
                raise ValueError(f"env.ball_physics.peg_restitution must be [lo, hi] in [0, 1], got {peg_e}")
        prs = bp.get("peg_restitution_speed")
        prs = dict(prs) if prs is not None and bool(dict(prs).get("enable", False)) else None
        if prs is not None:
            # 2026-11-18 sys-ID audit: PhysX resolves with a fixed physx_e (the peg scheme with lo = hi), the rescale
            # sets the outgoing normal speed; replaces the U(lo, hi) draw
            pe = float(prs.get("physx_e", 0.5))
            peg_e = (pe, pe)
        ball_mat = env_cfg.scene.ball.spawn.physics_material
        lb = bp.get("learned")
        lb = dict(lb) if lb is not None and bool(lb.get("enable", False)) else None
        params = {
            "wall_restitution": None if bp.get("wall_restitution") is None else float(bp["wall_restitution"]),
            "wall_restitution_spread": float(bp.get("wall_restitution_spread", 0.0)),
            "wall_static_friction": float(bp.get("wall_static_friction", 0.09)),
            "wall_dynamic_friction": float(bp.get("wall_dynamic_friction", 0.06)),
            "decel_speeds": None if drag is None else [float(v) for v in bp["decel_speeds"]],
            "decel": None if drag is None else [float(v) for v in drag],
            "native_decel": None if drag is None else [float(v) for v in bp.get("native_decel", [0.0] * len(drag))],
            "decel_spread": float(bp.get("decel_spread", 0.0)),
            "drag_torque": bool(bp.get("drag_torque", True)),
            "ball_model": model,
            "sliding_friction": None if bp.get("sliding_friction") is None else float(bp["sliding_friction"]),
            "sliding_friction_spread": float(bp.get("sliding_friction_spread", 0.0)),
            "sliding_static_ratio": float(bp.get("sliding_static_ratio", 1.5)),
            "rolling_decel": None if bp.get("rolling_decel") is None else float(bp["rolling_decel"]),
            "rolling_decel_spread": float(bp.get("rolling_decel_spread", 0.0)),
            "peg_restitution": peg_e,
            "ball_restitution_nominal": float(ball_mat.restitution),
        }
        if lb is not None:
            # s2r12n: the learned ball model N (frozen; sysid_study data/ball_net/frozen_models.pt) on top of slide_roll.
            if model != "slide_roll":
                raise ValueError("env.ball_physics.learned needs ball_model slide_roll (N was trained on top of it)")
            path = str(lb.get("path", ""))
            m = load_learned_ball(path)
            note = f"Learned ball model N ({path}, width {m['width']}): "
            if bool(lb.get("use_model_physics", True)):
                # N's own physics values (combined, as N used them) -> this module's material conventions: the Wall_*
                # value is the one PhysX averages with the ball's nominal restitution / dynamic friction
                e_b, mu_b = params["ball_restitution_nominal"], float(ball_mat.dynamic_friction)
                # 2026-11-18 knobs (default false = as s2r12n): keep_rolling_decel keeps the configured rolling_decel
                # (and its spread) instead of N's 0.016 m/s^2; keep_wall keeps the configured Wall_* restitution and
                # friction, and N's bounce map is shifted so that its mean restitution is their combined value.
                keep_roll, keep_wall = bool(lb.get("keep_rolling_decel", False)), bool(lb.get("keep_wall", False))
                if not keep_wall:
                    params["wall_restitution"] = 2.0 * m["e"] - e_b
                    params["wall_static_friction"] = params["wall_dynamic_friction"] = 2.0 * m["mu_w"] - mu_b
                params["sliding_friction"] = m["mu_s"]
                if not keep_roll:
                    params["rolling_decel"] = m["b"]
                note += (f"its physics replace the configured nominal values (spreads kept): combined wall restitution "
                         f"{m['e']:.4f} (Wall_* {params['wall_restitution']:.4f}), combined wall friction {m['mu_w']:.4f} "
                         f"(Wall_* {params['wall_dynamic_friction']:.4f}), sliding friction {m['mu_s']:.4f}, rolling "
                         f"resistance {m['b']:.4f} m/s^2; ") if not (keep_roll or keep_wall) else (
                         f"its physics replace the configured values except: rolling resistance "
                         f"{params['rolling_decel']:.4f} m/s^2 ({'configured' if keep_roll else 'N'}), Wall_* restitution "
                         f"{params['wall_restitution']:.4f} / friction {params['wall_dynamic_friction']:.4f} "
                         f"({'configured; N bounce shifted to it' if keep_wall else 'N'}), sliding friction {m['mu_s']:.4f}; ")
            else:
                keep_wall = False
            params["learned"] = {"path": path, "e_nominal": 0.5 * (params["ball_restitution_nominal"] + params["wall_restitution"])
                                 if params["wall_restitution"] is not None else m["e"]}
            if keep_wall:  # N's bounce mean (its own combined e) moves to the configured combined restitution
                params["learned"]["e_nominal"] = m["e"]
            for key in ("peg_contact_dist", "wall_tol", "v_min"):
                if lb.get(key) is not None:
                    params["learned"][key] = float(lb[key])
            for key in ("free_motion", "bounce"):
                if lb.get(key) is not None:
                    params["learned"][key] = bool(lb[key])
            note += ("free-motion force " + ("on" if params["learned"].get("free_motion", True) else "OFF") +
                     ", wall-bounce override " + ("on" if params["learned"].get("bounce", True) else "OFF"))
            notes.append(note)
        if drag is not None and not (len(params["decel_speeds"]) == len(params["decel"]) == len(params["native_decel"])):
            raise ValueError("env.ball_physics: decel_speeds, decel and native_decel need the same length")
        if model == "slide_roll":
            # PhysX caps a body's spin at 100 rad/s by default: a 7 mm ball could then roll only up to 0.7 m/s
            w_max = float(bp.get("max_angular_velocity", 1000.0))
            env_cfg.scene.ball.spawn.rigid_props.max_angular_velocity = math.degrees(w_max)  # Isaac Lab: deg/s
            notes.append(f"Ball spin cap {w_max:.0f} rad/s (rolling possible up to {w_max * BALL_RADIUS:.1f} m/s)")
        if peg_e is not None:
            # every ball contact takes the other body's restitution (see the module docstring)
            ball_mat.restitution = 1.0
            ball_mat.restitution_combine_mode = "min"
            notes.append(
                f"Ball-peg restitution U{peg_e} per game and peg: ball material restitution 1.0 with combine mode 'min'; "
                f"walls, Ground and sliders get (ball {params['ball_restitution_nominal']} + their own) / 2, as before"
            )
        if prs is not None:
            params["peg_rescale"] = {
                "e_hi": float(prs.get("e_hi", 0.85)), "e_lo": float(prs.get("e_lo", 0.5)),
                "w0": float(prs.get("w0", 0.6)), "w1": float(prs.get("w1", 1.2)),
                "factor": tuple(float(v) for v in prs.get("factor", (1.0, 1.0))),
                "v_min": float(prs.get("v_min", 0.05)),
                "contact_dist": float(prs.get("contact_dist", BALL_RADIUS + PEG_RADIUS + 0.003)),
            }
            r = params["peg_rescale"]
            notes.append(f"Ball-peg restitution by impact speed w (sys-ID audit 2026-11-18): PhysX e {peg_e[0]}, then the "
                         f"outgoing normal speed rescaled to e(w) w, e = {r['e_hi']} up to {r['w0']} m/s, linear to "
                         f"{r['e_lo']} at {r['w1']} m/s, flat beyond, x U{r['factor']} per game and peg (replaces the "
                         f"U(lo, hi) draw)")
        pf = bp.get("peg_friction")
        if pf is not None and bool(dict(pf).get("enable", False)):
            params["peg_friction"] = (float(pf.get("dynamic", 0.2)), float(pf.get("static_ratio", 1.5)))
            notes.append(f"Ball-peg friction (sys-ID audit 2026-11-18): combined dynamic {params['peg_friction'][0]}, "
                         f"static x{params['peg_friction'][1]} (Peg_* materials)")
        sh = bp.get("static_hold")
        if sh is not None and bool(dict(sh).get("enable", False)):
            # 2026-11-18: static rolling hold (a resting ball stays put on a slightly tilted board, as on the rig):
            # below v_max the rolling resistance is at least a (BallDrag.drag; a ball at rest stays while the rolling
            # pull (5/7) g sin(tilt) is below a)
            params["static_hold"] = (float(sh.get("v_max", 0.01)), float(sh.get("a", 0.05)))
            notes.append(f"Static hold: below {params['static_hold'][0]} m/s the rolling resistance is at least "
                         f"{params['static_hold'][1]} m/s^2 (a resting ball stays up to a tilt of "
                         f"{math.degrees(math.asin(min(1.0, params['static_hold'][1] / (5 / 7 * 9.81)))):.2f} deg)")
        env_cfg.events.ball_physics = EventTerm(func=reset_ball_physics, mode="reset", params=params)
        # Keep the pegs off the walls: the fitted wall friction (Wall_* is shared by ball and peg contacts) would brake
        # a peg pressed against a wall while it slides along it (CPU smoke 2026-10-30: the x joint, damping 10, lagged
        # the magnet by 11-15 mm along the end wall). The joints' position limits stop the peg ``peg_wall_gap`` short
        # of the measured wall faces instead (the rig's safe box keeps the magnet >= 1 cm from the walls anyway).
        gap = bp.get("peg_wall_gap")
        if gap is not None:
            gap = float(gap)
            ev = env_cfg.events
            half_x, y_pos, y_neg = 0.16, 0.2151, 0.2089  # measured wall faces (module header)
            lim_x = half_x - PEG_RADIUS - gap
            ev.init_joint_limits_x.params["lower"] = max(float(ev.init_joint_limits_x.params["lower"]), -lim_x)
            ev.init_joint_limits_x.params["upper"] = min(float(ev.init_joint_limits_x.params["upper"]), lim_x)
            ev.init_joint_limits_y1.params["lower"] = max(float(ev.init_joint_limits_y1.params["lower"]), -(y_neg - PEG_RADIUS - gap))
            ev.init_joint_limits_y2.params["upper"] = min(float(ev.init_joint_limits_y2.params["upper"]), y_pos - PEG_RADIUS - gap)
            notes.append(
                f"Peg joint limits {gap * 1000:.1f} mm short of the walls: x +-{ev.init_joint_limits_x.params['upper']:.4f}, "
                f"y1 >= {ev.init_joint_limits_y1.params['lower']:.4f}, y2 <= {ev.init_joint_limits_y2.params['upper']:.4f}"
            )
        if model == "drag_curve":
            board = (f"deceleration {params['decel']} m/s^2 at {params['decel_speeds']} m/s (PhysX native "
                     f"{params['native_decel']}), x(1 +- {params['decel_spread']}) per game")
        else:
            board = (f"slide/roll: ball-board sliding friction {params['sliding_friction']} x(1 +- "
                     f"{params['sliding_friction_spread']}), rolling resistance {params['rolling_decel']} m/s^2 x(1 +- "
                     f"{params['rolling_decel_spread']}) per game")
        notes.append(
            f"Ball physics (env.ball_physics, {model}): wall restitution {params['wall_restitution']} +- "
            f"{params['wall_restitution_spread']}, wall friction {params['wall_static_friction']}/"
            f"{params['wall_dynamic_friction']}, {board}"
        )
    for note in notes:
        print(note, flush=True)
    return notes
