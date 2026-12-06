"""Board geometry fix (env.board_geometry; built 2026-11-18 for the new sys-ID recipe; OFF unless enabled).

The simulated end walls are not where the USD says. klask_new.usd places Wall_1 (+y) and Wall_2 (-y) through fixed
joints to the Ground (joint frames in scaled body units), and PhysX puts the wall bodies at y = +0.2401 / -0.2339, so
the wall faces the ball meets are at y = +0.2151 / -0.2089 (sim_fidelity.py header; measured with a slow ball
2026-10-30; r2_scratch_full README "FLAG"). With the training holes at y = -/+0.1755 the ball centre therefore stops
26.4 mm behind the -y hole but 32.6 mm behind the +y hole.

The rig: the ball centre stops 25.9 mm behind the hole centre at the end wall (median u_max of 1,424 real end-wall
bounces away from the holes, perspective-corrected). The rig launch file
(play_5bar_launch.py OWN_GOAL_KEEPOUT) has the hole centre 33.5 mm off the back wall, i.e. 26.5 mm for the ball centre.

With ``enable: true`` this module moves the two end walls so that their faces are at ``end_wall_face_y`` (default
[-0.2084, +0.2084] = -/+(0.1755 + 0.0259 + 0.007): both holes 25.9 mm, the +y wall 6.7 mm in, the -y wall 0.5 mm in):
  - spawn: the klask articulation's spawn function is wrapped; right after the USD is referenced into the stage (before
    the environments are cloned and before PhysX parses anything) the fixed joints ground_to_wall_1 / ground_to_wall_2
    get a new physics:localPos0 (y) so the wall body centre sits half a wall thickness behind the wanted face;
  - peg joint limits: the startup events init_joint_limits_y1 / y2 are clamped so each peg stays ``peg_wall_gap``
    (env.ball_physics.peg_wall_gap, else 0) short of the moved face, as sim_fidelity.apply_sim_fidelity_cfg does for
    the old faces (it only ever tightens a limit);
  - the learned ball model N (sim_fidelity.LearnedBallDrag) detects wall bounces from the ball-centre limits; it reads
    them from ``env.board_ball_y_limits``, which install_board_geometry sets (face -/+ ball radius);
  - the mixed-mode serve sampler (sim_fidelity.reset_serve, not used by corner kicks) gets the new half_y_pos/neg.
  - after gym.make, install_board_geometry checks the wall bodies' PhysX positions against the wanted faces.
Not changed: the side walls, the goal holes (env.goal_hole_y), the drawn goal discs, the command brake box, the
corner-kick positions and env.aim_reward.wall_y (aim off in the recipe; set it by hand if aim is used with this).

Off (block absent or enable false): nothing here runs; train_dreamer.py and evaluation.py do not import this module.
"""

from __future__ import annotations

import math

BALL_RADIUS = 0.007
PEG_RADIUS = 0.0075
OLD_FACES = (-0.2089, 0.2151)  # measured faces of the unmodified articulation (sim_fidelity.py header)
DEFAULT_FACES = (-0.2084, 0.2084)  # -/+(0.1755 + 0.0259 + 0.007)
# (joint, wall body, sign of the wall's face side): the face is the wall side toward the board centre
_WALL_JOINTS = (("ground_to_wall_2", "Wall_2", -1), ("ground_to_wall_1", "Wall_1", +1))
_PENDING: dict = {}  # spawn parameters for _spawn_klask_board_fix (set by apply_board_geometry_cfg)


def board_geometry_block(env_config) -> dict | None:
    """env.board_geometry as a plain dict when enabled, else None."""
    raw = env_config.get("board_geometry", None) if hasattr(env_config, "get") else getattr(env_config, "board_geometry", None)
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
    faces = tuple(float(v) for v in raw.get("end_wall_face_y", DEFAULT_FACES))
    if len(faces) != 2 or not (-0.23 < faces[0] < -0.19 and 0.19 < faces[1] < 0.23):
        raise ValueError(f"env.board_geometry.end_wall_face_y must be [neg, pos] near -/+0.21 m, got {faces}")
    return {"end_wall_face_y": faces, "tol": float(raw.get("check_tol", 0.0002))}


def _edit_walls(root_path: str, faces) -> list[str]:
    """Move the end walls of the klask prim at root_path (one env) so that their faces sit at ``faces``."""
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Gf, UsdGeom

    stage = get_current_stage()
    notes = []
    for (joint_name, wall_name, side), face in zip(_WALL_JOINTS, faces):
        joint = stage.GetPrimAtPath(f"{root_path}/Board/Joints/{joint_name}")
        wall = stage.GetPrimAtPath(f"{root_path}/Board/{wall_name}")
        ground = stage.GetPrimAtPath(f"{root_path}/Board/Ground")
        if not (joint.IsValid() and wall.IsValid() and ground.IsValid()):
            raise RuntimeError(f"env.board_geometry: {root_path}/Board/Joints/{joint_name}, {wall_name} or Ground missing")
        s0 = UsdGeom.Xformable(ground).GetLocalTransformation().ExtractRotationMatrix().GetRow(1).GetLength()
        s1 = UsdGeom.Xformable(wall).GetLocalTransformation().ExtractRotationMatrix().GetRow(1).GetLength()
        half = 0.5 * float(wall.GetAttribute("size").Get() or 1.0) * s1  # half wall thickness along y (cube)
        lp0 = joint.GetAttribute("physics:localPos0").Get()
        lp1 = joint.GetAttribute("physics:localPos1").Get()
        centre_old = lp0[1] * s0 - lp1[1] * s1  # wall body centre in the Ground frame (Ground at the env origin)
        centre_new = float(face) + side * half
        new_y = (centre_new + lp1[1] * s1) / s0
        joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(float(lp0[0]), float(new_y), float(lp0[2])))
        _PENDING.setdefault("centres", {})[wall_name] = centre_new
        notes.append(f"{wall_name}: centre {centre_old:+.4f} -> {centre_new:+.4f} m (face {centre_old - side * half:+.4f} -> "
                     f"{face:+.4f})")
    return notes


def _spawn_klask_board_fix(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The klask articulation's spawn with the end walls moved (env.board_geometry): Isaac Lab's spawn_from_usd, then
    the wall joints of every spawned copy are edited before the scene is cloned and simulated."""
    from isaaclab.sim.spawners.from_files import spawn_from_usd
    from isaaclab.sim.utils import find_matching_prim_paths

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    faces = _PENDING.get("end_wall_face_y")
    if faces is None:
        raise RuntimeError("env.board_geometry: spawn without apply_board_geometry_cfg")
    paths = find_matching_prim_paths(prim_path)
    notes = []
    for p in paths:
        notes = _edit_walls(p, faces)
    print(f"Board geometry: end walls moved in {len(paths)} spawned klask prim(s): " + "; ".join(notes), flush=True)
    _PENDING["spawned"] = len(paths)
    return prim


def apply_board_geometry_cfg(env_cfg, env_config) -> dict | None:
    """Before gym.make, after apply_sim_fidelity_cfg: wrap the klask spawn, clamp the peg y limits, set the serve
    sampler's wall faces. Returns the block for install_board_geometry (None when off)."""
    cfg = board_geometry_block(env_config)
    if cfg is None:
        return None
    neg, pos = cfg["end_wall_face_y"]
    _PENDING.clear()
    _PENDING["end_wall_face_y"] = (neg, pos)
    spawn = env_cfg.scene.klask.spawn
    spawn.func = _spawn_klask_board_fix
    notes = [f"end-wall faces y = {neg:+.4f} / {pos:+.4f} m (were {OLD_FACES[0]:+.4f} / {OLD_FACES[1]:+.4f})"]
    bp = env_config.get("ball_physics", None) if hasattr(env_config, "get") else getattr(env_config, "ball_physics", None)
    gap = None
    if bp is not None and bool(bp.get("enable", False)) and bp.get("peg_wall_gap") is not None:
        gap = float(bp.get("peg_wall_gap"))
    gap = 0.0 if gap is None else gap
    ev = env_cfg.events
    y1, y2 = getattr(ev, "init_joint_limits_y1", None), getattr(ev, "init_joint_limits_y2", None)
    if y1 is not None:
        y1.params["lower"] = max(float(y1.params["lower"]), neg + PEG_RADIUS + gap)
    if y2 is not None:
        y2.params["upper"] = min(float(y2.params["upper"]), pos - PEG_RADIUS - gap)
    notes.append(f"peg y limits {gap * 1000:.1f} mm short of the faces: y1 >= "
                 f"{y1.params['lower'] if y1 is not None else 'n/a'}, y2 <= {y2.params['upper'] if y2 is not None else 'n/a'}")
    ball_ev = getattr(ev, "reset_ball_position", None)
    if ball_ev is not None and getattr(ball_ev.func, "__name__", "") == "reset_serve":
        ball_ev.params["half_y_pos"] = pos
        ball_ev.params["half_y_neg"] = -neg
        notes.append("mixed-mode serve sampler uses the new faces")
    print("Board geometry (env.board_geometry): " + "; ".join(notes), flush=True)
    return cfg


def move_goal_holes(env_cfg, hole_y: float) -> list[str]:
    """Goal holes at y = -/+hole_y in every termination, reward and opponent-reward term that names a KLASK_PARAMS hole,
    exactly as train_dreamer._make_env does for env.goal_hole_y. Used by the evaluation env's env.eval_train_geometry
    option (2026-11-18), so that matches between new-recipe policies have the training holes."""
    from klask_rl.assets.robots.klask_params import KLASK_PARAMS as _KP
    from klask_rl.tasks.manager_based.klask_rl.env_cfg.klask_rl_rewards_cfg import _opponent_reward_terms

    old = {tuple(_KP["player_goal"]): -1.0, tuple(_KP["opponent_goal"]): 1.0}
    moved = []
    groups = [("terminations", env_cfg.terminations), ("rewards", getattr(env_cfg, "rewards", None)),
              ("opponent_rewards", _opponent_reward_terms)]
    for gname, group in groups:
        if group is None:
            continue
        items = group.items() if isinstance(group, dict) else vars(group).items()
        for name, term in items:
            params = getattr(term, "params", None)
            if not isinstance(params, dict):
                continue
            for key in ("goal", "own_goal", "other_goal"):
                g = params.get(key)
                if g is not None and tuple(g) in old:
                    params[key] = (g[0], old[tuple(g)] * float(hole_y), g[2])
                    moved.append(f"{gname}.{name}.{key}")
    print(f"Goal holes moved to y = -/+{float(hole_y)} m (evaluation, train geometry) in: {', '.join(moved) or 'NOTHING'}")
    return moved


def install_board_geometry(env, cfg: dict) -> dict:
    """After gym.make: env.board_ball_y_limits for the learned ball model, and a check of the wall bodies in PhysX."""
    neg, pos = cfg["end_wall_face_y"]
    if _PENDING.get("spawned", 0) < 1:
        raise RuntimeError("env.board_geometry: the klask spawn was not wrapped (no wall was moved)")
    env.board_ball_y_limits = (neg + BALL_RADIUS, pos - BALL_RADIUS)
    klask = env.scene["klask"]
    org = env.scene.env_origins
    out = {}
    for _, wall_name, _side in _WALL_JOINTS:
        ids = klask.find_bodies([wall_name])[0]
        y = (klask.data.body_pos_w[:, ids[0], 1] - org[:, 1]).float()
        want = float(_PENDING["centres"][wall_name])
        err = float((y - want).abs().max())
        out[wall_name] = (float(y.mean()), want, err)
        if err > cfg["tol"]:
            raise RuntimeError(f"env.board_geometry: {wall_name} body at y {float(y.mean()):+.4f}, wanted {want:+.4f} "
                               f"(max error {err * 1000:.2f} mm)")
    env.board_geometry_info = {"faces": (neg, pos), "walls": out}
    print("Board geometry installed: " + ", ".join(f"{k} body y {v[0]:+.4f} (wanted {v[1]:+.4f}, err {v[2] * 1e3:.3f} mm)"
                                                   for k, v in out.items())
          + f"; ball-centre limits for N y {env.board_ball_y_limits}", flush=True)
    return env.board_geometry_info
