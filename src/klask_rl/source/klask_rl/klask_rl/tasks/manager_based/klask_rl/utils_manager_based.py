import cv2
import isaaclab.utils.math as math_utils
import numpy as np
import torch
import torch.nn.functional as F
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import Camera, RayCasterCamera, TiledCamera
from klask_rl.assets.robots.klask_params import KLASK_PARAMS


def _pad_image_to_target(images: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Zero-pad image tensor (N, H, W, C) to (N, target_h, target_w, C)."""
    _, h, w, _ = images.shape
    pad_bottom = target_h - h
    pad_right = target_w - w
    if pad_bottom > 0 or pad_right > 0:
        # For (N, H, W, C): pad W on the right and H on the bottom.
        images = F.pad(images, (0, 0, 0, pad_right, 0, pad_bottom), value=0)
    return images


def padded_image(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
    data_type: str = "rgb",
    target_h: int = 64,
    target_w: int = 64,
) -> torch.Tensor:
    """Return a raw (unnormalized) camera image zero-padded to (target_h, target_w).

    Padding is applied to the right and bottom so that the original image
    occupies the top-left corner.  The result has shape (N, target_h, target_w, C)
    with the same dtype as the sensor output (typically uint8 for RGB).
    """
    sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]
    images = sensor.data.output[data_type]  # (N, H, W, C)
    return _pad_image_to_target(images, target_h, target_w)


def padded_image_rotated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
    data_type: str = "rgb",
    target_h: int = 64,
    target_w: int = 64,
) -> torch.Tensor:
    """Return a 180°-rotated camera image zero-padded to (target_h, target_w).

    This provides the opponent's perspective by rotating the player camera
    image by 180° (equivalent to ``torch.rot90(…, k=2)``) without requiring
    a second physical camera in the scene.
    """
    sensor: TiledCamera | Camera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]
    images = sensor.data.output[data_type]  # (N, H, W, C)
    # 180° rotation on the spatial (H, W) dimensions before padding
    images = torch.rot90(images, k=2, dims=[1, 2])
    return _pad_image_to_target(images, target_h, target_w)


# ---------------------------------------------------------------------------
# Sprite-rendered image observations
# ---------------------------------------------------------------------------

# Board aspect ratio: 420mm x 320mm = 21:16 base ratio (same as env_cfg_utils.py).
_BOARD_BASE_H = 21
_BOARD_BASE_W = 16

# Lazy renderer cache: keyed by (sprite_dir, bg_path, out_w, out_h)
_renderer_cache: dict = {}
# Per-step image cache so the opponent view can reuse the player's render.
_sprite_image_cache: dict = {}


def _sprite_camera_params(image_size: int) -> tuple[int, int]:
    """Derive (cam_h, cam_w) from a square image size using the board aspect ratio."""
    scale = min(image_size // _BOARD_BASE_H, image_size // _BOARD_BASE_W)
    return scale * _BOARD_BASE_H, scale * _BOARD_BASE_W


_board_renderer_module_cache: dict = {}


_AUG_AXES = ("brightness", "contrast", "gamma", "color_temp", "saturation", "hue", "blur")  # blur: not precomputed


def _aug_cfg_to_dict(cfg) -> dict | None:
    """Normalise an AugmentationCfg or dict to a plain dict (None passthrough)."""
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return cfg
    out = {"hold_per_episode": bool(getattr(cfg, "hold_per_episode", True))}
    for axis in _AUG_AXES:
        axis_cfg = getattr(cfg, axis, None)
        if axis_cfg is None:
            continue
        out[axis] = {
            "enabled": bool(getattr(axis_cfg, "enabled", False)),
            "range": list(getattr(axis_cfg, "range", (0.0, 0.0))),
            "levels": int(getattr(axis_cfg, "levels", 1)),
        }
    return out


def _aug_hold_per_episode(cfg) -> bool:
    if cfg is None:
        return True
    if isinstance(cfg, dict):
        return bool(cfg.get("hold_per_episode", True))
    return bool(getattr(cfg, "hold_per_episode", True))


def _load_board_renderer_module(sprite_dir: str):
    if sprite_dir in _board_renderer_module_cache:
        return _board_renderer_module_cache[sprite_dir]
    import importlib.util
    import os

    renderer_path = os.path.join(os.path.dirname(os.path.dirname(sprite_dir)), "board_renderer.py")
    spec = importlib.util.spec_from_file_location("board_renderer", renderer_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _board_renderer_module_cache[sprite_dir] = mod
    return mod


def _get_renderer(
    sprite_dir: str,
    background_path: str,
    cam_w: int,
    cam_h: int,
    augmentation_cfg=None,
    biscuit_sprite_dir=None,
):
    """Return a cached BoardRenderer (keyed by augmentation_cfg too). biscuit_sprite_dir (env.biscuits on): the renderer
    also holds the biscuit sprites; None builds exactly the renderer of before."""
    mod = _load_board_renderer_module(sprite_dir)
    aug_dict = _aug_cfg_to_dict(augmentation_cfg)
    aug_key = mod.freeze_aug_cfg(aug_dict)
    key = (sprite_dir, background_path, cam_w, cam_h, aug_key)
    extra = {}
    if biscuit_sprite_dir is not None:
        key = key + (("biscuits", biscuit_sprite_dir),)
        extra["biscuit_sprite_dir"] = biscuit_sprite_dir
    if key not in _renderer_cache:
        _renderer_cache[key] = mod.BoardRenderer(
            sprite_dir=sprite_dir,
            background_path=background_path,
            output_size=(cam_w, cam_h),
            fast_mode=False,
            target_frame="sim",
            augmentation_cfg=aug_dict,
            **extra,
        )
    return _renderer_cache[key]


def _biscuits_np(env):
    """(positions (N, K, 2) np, free (N, K) np, stuck (N, K) np) of the env's biscuits in play, or None when the env has
    none (env.biscuits off, or before the first reset). Free ones are drawn below the pegs, stuck ones above (they ride
    up the peg; the camera sees them on top of it)."""
    sim = getattr(env, "biscuit_sim", None)
    if sim is None:
        return None
    p, vis = sim.core.render_state()
    stuck = vis & ((sim.core.mode == 1) | (sim.core.mode == 2))
    return p.cpu().numpy(), (vis & ~stuck).cpu().numpy(), stuck.cpu().numpy()


def _get_aug_ids_np(env: ManagerBasedRLEnv, num_variants: int) -> np.ndarray:
    """Per-env aug_ids: env.sprite_aug_id when hold=True, fresh randint when hold=False, zeros otherwise."""
    if num_variants <= 1:
        return np.zeros(env.num_envs, dtype=np.int64)
    aug_cfg = getattr(env.cfg, "augmentation_cfg", None)
    if not _aug_hold_per_episode(aug_cfg):
        return np.random.randint(0, num_variants, size=env.num_envs).astype(np.int64)
    buf = getattr(env, "sprite_aug_id", None)
    if buf is not None and buf.shape[0] == env.num_envs:
        return buf.cpu().numpy()
    return np.zeros(env.num_envs, dtype=np.int64)


def _get_blur_np(env: ManagerBasedRLEnv) -> np.ndarray:
    """Per-env blur sigma [output px] (augmentation ``blur``, s2r12b): env.sprite_blur_sigma held per episode, a fresh draw
    per call with hold_per_episode false, zeros when blur is off."""
    aug_cfg = getattr(env.cfg, "augmentation_cfg", None)
    levels = _blur_levels(env)
    if levels is None:
        return np.zeros(env.num_envs)
    if not _aug_hold_per_episode(aug_cfg):
        return levels[np.random.randint(0, len(levels), size=env.num_envs)]
    buf = getattr(env, "sprite_blur_sigma", None)
    if buf is not None and buf.shape[0] == env.num_envs:
        return buf.cpu().numpy()
    return np.zeros(env.num_envs)


def _blur_levels(env: ManagerBasedRLEnv):
    """np.ndarray of blur sigmas when augmentation.blur is enabled, else None (cached on the env)."""
    if not hasattr(env, "_sprite_blur_levels"):
        aug = _aug_cfg_to_dict(getattr(env.cfg, "augmentation_cfg", None))
        sprite_dir = getattr(env.cfg, "sprite_dir", None)
        levels = None
        if aug and sprite_dir is not None and (aug.get("blur") or {}).get("enabled"):
            levels = _load_board_renderer_module(sprite_dir).blur_levels(aug)
            print(f"Sprite blur augmentation: sigma levels {levels.tolist()} px, one per game", flush=True)
        env._sprite_blur_levels = levels
    return env._sprite_blur_levels


def sprite_rendered_image(
    env: ManagerBasedRLEnv,
    peg1_cfg: SceneEntityCfg,
    peg2_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    target_h: int = 128,
    target_w: int = 128,
    rotate: bool = False,
) -> torch.Tensor:
    """Render sprite-based board images from sim state positions.

    Returns a ``(N, target_h, target_w, 3)`` uint8 RGB tensor on the env device.
    The unpadded render is cached so ``sprite_rendered_image_rotated`` can reuse it.

    When ``rotate=True`` the three 2D positions (peg1, peg2, ball) are negated
    before being passed to the renderer — equivalent to a 180° rotation of the
    board around its centre. Combined with swapping the ``peg1_cfg`` / ``peg2_cfg``
    arguments this produces the opponent's ego-frame view: the opponent's own
    peg is drawn at the bottom with the ``left_peg`` sprite (matching how the
    player was trained).
    """
    cfg = env.cfg
    cam_h, cam_w = _sprite_camera_params(min(target_h, target_w))
    aug_cfg = getattr(cfg, "augmentation_cfg", None)
    renderer = _get_renderer(cfg.sprite_dir, cfg.background_path, cam_w, cam_h, aug_cfg,
                             getattr(cfg, "biscuit_sprite_dir", None))
    aug_ids_np = _get_aug_ids_np(env, renderer.num_variants)
    blur_np = _get_blur_np(env)
    bis = _biscuits_np(env)

    # Extract positions from scene (sim frame, origin at board centre)
    peg1_pos = body_xy_pos_w(env, peg1_cfg)  # (N, 2) GPU tensor
    peg2_pos = body_xy_pos_w(env, peg2_cfg)  # (N, 2) GPU tensor
    ball_pos = root_xy_pos_w(env, ball_cfg)  # (N, 2) GPU tensor

    if rotate:
        peg1_pos = -peg1_pos
        peg2_pos = -peg2_pos
        ball_pos = -ball_pos

    # Transfer to CPU once (batch)
    peg1_np = peg1_pos.cpu().numpy()
    peg2_np = peg2_pos.cpu().numpy()
    ball_np = ball_pos.cpu().numpy()

    # Render per env, collect RGB images
    N = env.num_envs
    images_np = np.empty((N, cam_h, cam_w, 3), dtype=np.uint8)
    for i in range(N):
        if bis is None:
            bgr = renderer.render(peg1_np[i], peg2_np[i], ball_np[i], aug_id=int(aug_ids_np[i]), blur_sigma=float(blur_np[i]))
        else:
            bxy, bst = bis[0][i][bis[1][i]], bis[0][i][bis[2][i]]
            bgr = renderer.render(peg1_np[i], peg2_np[i], ball_np[i], aug_id=int(aug_ids_np[i]), blur_sigma=float(blur_np[i]),
                                  biscuits_m=-bxy if rotate else bxy, biscuits_top_m=-bst if rotate else bst)
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=images_np[i])

    # To GPU tensor and cache for opponent view
    tensor = torch.from_numpy(images_np).to(env.device)
    _sprite_image_cache.clear()
    _sprite_image_cache["images"] = tensor

    return _pad_image_to_target(tensor, target_h, target_w)


def sprite_rendered_image_rotated(
    env: ManagerBasedRLEnv,
    peg1_cfg: SceneEntityCfg,
    peg2_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    target_h: int = 128,
    target_w: int = 128,
) -> torch.Tensor:
    """Return 180-degree-rotated sprite image for the opponent view.

    Reuses the cached render from ``sprite_rendered_image`` to avoid rendering
    twice per step.
    """
    if "images" not in _sprite_image_cache:
        raise RuntimeError(
            "sprite_rendered_image_rotated called before sprite_rendered_image. "
            "Ensure the 'image' observation group is defined before 'opponent_image' "
            "in DreamerSpriteObservationsCfg so rendering happens first."
        )
    images = _sprite_image_cache.pop("images")
    rotated = torch.rot90(images, k=2, dims=[1, 2])
    return _pad_image_to_target(rotated, target_h, target_w)


def sprite_rendered_image_parity_player(
    env: ManagerBasedRLEnv,
    peg1_cfg: SceneEntityCfg,
    peg2_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    target_h: int = 128,
    target_w: int = 128,
) -> torch.Tensor:
    """Render player images with even/odd env parity split.

    Even envs: natural render — left_peg sprite at bottom (player's own peg).
    Odd  envs: rot90 of the opponent-ego render — right_peg style at bottom.

    Both renders are cached under ``_sprite_image_cache["natural"]`` and
    ``_sprite_image_cache["opp_ego"]`` for ``sprite_rendered_image_parity_opponent``
    to consume. This function must be called before that one (image group before
    opponent_image group in DreamerSpriteObservationsCfg).

    After trajectory mirroring in the replay buffer the encoder sees a 50/50
    split between left_peg-at-bottom and right_peg-at-bottom views, which
    trains the model to generalise across both physical board sides.
    """
    cfg = env.cfg
    cam_h, cam_w = _sprite_camera_params(min(target_h, target_w))
    aug_cfg = getattr(cfg, "augmentation_cfg", None)
    renderer = _get_renderer(cfg.sprite_dir, cfg.background_path, cam_w, cam_h, aug_cfg,
                             getattr(cfg, "biscuit_sprite_dir", None))
    aug_ids_np = _get_aug_ids_np(env, renderer.num_variants)
    blur_np = _get_blur_np(env)
    N = env.num_envs
    bis = _biscuits_np(env)

    # Extract positions (env frame, origin at board centre).
    peg1_pos = body_xy_pos_w(env, peg1_cfg)  # Peg_1 — player half, y < 0
    peg2_pos = body_xy_pos_w(env, peg2_cfg)  # Peg_2 — opponent half, y > 0
    ball_pos = root_xy_pos_w(env, ball_cfg)

    # CPU transfer — one trip for all three positions and both render passes.
    pos_np = torch.cat([peg1_pos, peg2_pos, ball_pos], dim=-1).cpu().numpy()
    p1_np, p2_np, b_np = pos_np[:, 0:2], pos_np[:, 2:4], pos_np[:, 4:6]
    # Negated/swapped positions for the opponent-ego render.
    p1r_np = -p2_np  # Peg_2 negated → appears at bottom in opp-ego frame
    p2r_np = -p1_np  # Peg_1 negated → appears at top
    br_np = -b_np

    # Single combined loop: render natural AND opp_ego per env.
    # Same aug_id for both renders so player_obs and opponent_obs share lighting.
    natural_np = np.empty((N, cam_h, cam_w, 3), dtype=np.uint8)
    opp_ego_np = np.empty((N, cam_h, cam_w, 3), dtype=np.uint8)
    for i in range(N):
        aug = int(aug_ids_np[i])
        sig = float(blur_np[i])
        if bis is None:
            bgr = renderer.render(p1_np[i], p2_np[i], b_np[i], aug_id=aug, blur_sigma=sig)
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=natural_np[i])
            bgr = renderer.render(p1r_np[i], p2r_np[i], br_np[i], aug_id=aug, blur_sigma=sig)
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=opp_ego_np[i])
        else:  # env.biscuits: biscuits in play (free or stuck) drawn in both views, negated for the opponent's
            bxy, bst = bis[0][i][bis[1][i]], bis[0][i][bis[2][i]]
            bgr = renderer.render(p1_np[i], p2_np[i], b_np[i], aug_id=aug, blur_sigma=sig, biscuits_m=bxy, biscuits_top_m=bst)
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=natural_np[i])
            bgr = renderer.render(p1r_np[i], p2r_np[i], br_np[i], aug_id=aug, blur_sigma=sig, biscuits_m=-bxy,
                                  biscuits_top_m=-bst)
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=opp_ego_np[i])

    natural = torch.from_numpy(natural_np).to(env.device)
    opp_ego = torch.from_numpy(opp_ego_np).to(env.device)

    # Cache both for the opponent function.
    _sprite_image_cache.clear()
    _sprite_image_cache["natural"] = natural
    _sprite_image_cache["opp_ego"] = opp_ego

    # Even envs → natural; odd envs → rot90(opp_ego).  (Strided slices instead of a
    # boolean mask so the assignment does not synchronize with the GPU.)
    result = natural.clone()
    result[1::2] = torch.rot90(opp_ego[1::2], k=2, dims=[1, 2])

    return _pad_image_to_target(result, target_h, target_w)


def sprite_rendered_image_env0(
    env: ManagerBasedRLEnv,
    peg1_cfg: SceneEntityCfg,
    peg2_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    target_h: int = 128,
    target_w: int = 128,
) -> torch.Tensor:
    """Board image of env 0 only (natural view, Peg_1 at the bottom); zeros for the other envs.

    State-based runs (2026-10-09) keep ``image`` only for the occasional W&B game video of
    env 0: the model reads the state, and the trainer leaves the image out of the replay
    buffer (``trainer.buffer_exclude_keys``), so rendering every env would be wasted work.
    """
    cfg = env.cfg
    cam_h, cam_w = _sprite_camera_params(min(target_h, target_w))
    renderer = _get_renderer(cfg.sprite_dir, cfg.background_path, cam_w, cam_h, None)
    out = torch.zeros((env.num_envs, cam_h, cam_w, 3), dtype=torch.uint8, device=env.device)
    p1 = body_xy_pos_w(env, peg1_cfg)[0].cpu().numpy()
    p2 = body_xy_pos_w(env, peg2_cfg)[0].cpu().numpy()
    b = root_xy_pos_w(env, ball_cfg)[0].cpu().numpy()
    rgb = cv2.cvtColor(renderer.render(p1, p2, b, aug_id=0), cv2.COLOR_BGR2RGB)
    out[0] = torch.from_numpy(rgb).to(env.device)
    return _pad_image_to_target(out, target_h, target_w)


def sprite_rendered_image_parity_opponent(
    env: ManagerBasedRLEnv,
    peg1_cfg: SceneEntityCfg,
    peg2_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    target_h: int = 128,
    target_w: int = 128,
) -> torch.Tensor:
    """Return opponent images that mirror the parity split from the player function.

    Even envs: rot90(natural) — right_peg style at bottom (opponent's self).
    Odd  envs: opp_ego render — left_peg sprite at bottom (opponent's self).

    Reads both renders from the cache written by
    ``sprite_rendered_image_parity_player``, which must run first.
    The peg_cfg arguments are unused at runtime but kept so that
    ``apply_camera_size_to_env_cfg`` can find and override ``target_h``/``target_w``.
    """
    if "natural" not in _sprite_image_cache or "opp_ego" not in _sprite_image_cache:
        raise RuntimeError(
            "sprite_rendered_image_parity_opponent called before "
            "sprite_rendered_image_parity_player. Ensure the 'image' obs group "
            "is defined before 'opponent_image' in DreamerSpriteObservationsCfg."
        )
    natural = _sprite_image_cache.pop("natural")
    opp_ego = _sprite_image_cache.pop("opp_ego")

    # Even envs → rot90(natural); odd envs → opp_ego.
    result = opp_ego.clone()
    result[0::2] = torch.rot90(natural[0::2], k=2, dims=[1, 2])

    return _pad_image_to_target(result, target_h, target_w)


def set_joint_position_limits(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    lower: float,
    upper: float,
):
    """Override joint position limits in simulation for the specified joints.

    Useful when the USD asset has incorrect limits and they cannot be edited.
    Writes the given lower/upper bounds to PhysX for all environments.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    limits = asset.data.joint_pos_limits.clone()
    limits[:, joint_ids, 0] = lower
    limits[:, joint_ids, 1] = upper
    asset.write_joint_position_limit_to_sim(limits[:, joint_ids, :], joint_ids=joint_ids, warn_limit_violation=False)


def set_rigid_body_material(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
):
    """Set rigid body material properties to fixed values.

    Unlike ``randomize_rigid_body_material``, this simply writes the given
    values to the PhysX material buffer — no sampling, no buckets.
    Respects ``asset_cfg.body_ids`` so it can target a subset of bodies.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    materials = asset.root_physx_view.get_material_properties()
    all_ids = torch.arange(env.scene.num_envs, device="cpu")

    if isinstance(asset, Articulation) and asset_cfg.body_ids != slice(None):
        num_shapes_per_body = []
        for link_path in asset.root_physx_view.link_paths[0]:
            link_view = asset._physics_sim_view.create_rigid_body_view(link_path)
            num_shapes_per_body.append(link_view.max_shapes)
        for body_id in asset_cfg.body_ids:
            start_idx = sum(num_shapes_per_body[:body_id])
            end_idx = start_idx + num_shapes_per_body[body_id]
            materials[:, start_idx:end_idx, 0] = static_friction
            materials[:, start_idx:end_idx, 1] = dynamic_friction
            materials[:, start_idx:end_idx, 2] = restitution
    else:
        materials[:, :, 0] = static_friction
        materials[:, :, 1] = dynamic_friction
        materials[:, :, 2] = restitution

    asset.root_physx_view.set_material_properties(materials, all_ids)


def reset_player_velocity_toward_ball(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
):
    """Initialize player velocity toward the ball at episode reset.

    Reads ``env._init_velocity_speed`` (set by ``InitializationWrapper`` before
    calling ``env.reset()``) and writes the computed velocity into the physics
    simulation for the environments being reset.

    Running inside the event manager guarantees that the velocity is written
    *before* observations are read, so ``ActuatorModelWrapper`` sees the correct
    non-zero velocity in its state history buffer.

    If ``_init_velocity_speed`` is 0.0 (the default when the wrapper is absent),
    this function is a no-op.
    """
    speed = getattr(env, "_init_velocity_speed", 0.0)
    if speed <= 0.0:
        return

    klask_art: Articulation = env.scene["klask"]
    ball: RigidObject = env.scene["ball"]

    # Cache joint IDs lazily on first call.
    if not hasattr(env, "_init_vel_joint_ids"):
        x_ids, _ = klask_art.find_joints(["slider_to_peg_1"])
        y_ids, _ = klask_art.find_joints(["ground_to_slider_1"])
        env._init_vel_joint_ids = (x_ids[0], y_ids[0])
    x_id, y_id = env._init_vel_joint_ids

    # Player XY position from joint positions (prismatic joints; default = 0 = board centre).
    # joint_pos is updated by write_joint_state_to_sim in the earlier position-reset events.
    player_x = klask_art.data.joint_pos[env_ids, x_id]  # slider_to_peg_1 → X
    player_y = klask_art.data.joint_pos[env_ids, y_id]  # ground_to_slider_1 → Y

    # Ball XY relative to the environment origin.
    # root_pos_w is updated by mdp.reset_root_state_uniform in the ball-reset event.
    ball_xy = ball.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]

    direction_x = ball_xy[:, 0] - player_x
    direction_y = ball_xy[:, 1] - player_y
    norm = torch.sqrt(direction_x**2 + direction_y**2).clamp(min=1e-6)

    vel_2d = torch.stack([(direction_x / norm) * speed, (direction_y / norm) * speed], dim=1)  # [len(env_ids), 2]
    klask_art.write_joint_velocity_to_sim(vel_2d, joint_ids=[x_id, y_id], env_ids=env_ids)


def reset_sprite_augmentation(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
):
    """Sample a fresh sprite-augmentation variant per env at episode reset.

    Lazy-initialises ``env.sprite_aug_id`` as an int64 tensor of length
    ``num_envs`` on first call. Reads the env's ``augmentation_cfg`` to compute
    the total variant count via :func:`num_augmentation_variants` (a pure-config
    helper that doesn't require the renderer to exist yet).

    Becomes a no-op when augmentation is disabled or ``hold_per_episode`` is
    false (in which case the observation function resamples per call).
    """
    aug_cfg = getattr(env.cfg, "augmentation_cfg", None)
    sprite_dir = getattr(env.cfg, "sprite_dir", None)
    if sprite_dir is None:
        return  # not a sprite env; nothing to do
    mod = _load_board_renderer_module(sprite_dir)
    num_variants = mod.num_augmentation_variants(_aug_cfg_to_dict(aug_cfg))

    # Lazy-init or resize the per-env buffer (handles num_envs changes between
    # env constructions in the same Python process — eval after train, etc.).
    buf = getattr(env, "sprite_aug_id", None)
    if buf is None or buf.shape[0] != env.num_envs:
        env.sprite_aug_id = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    # Blur (augmentation.blur, s2r12b): one sigma per game, independent of the colour variant.
    levels = _blur_levels(env)
    if levels is not None and _aug_hold_per_episode(aug_cfg):
        sig = getattr(env, "sprite_blur_sigma", None)
        if sig is None or sig.shape[0] != env.num_envs:
            env.sprite_blur_sigma = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        pick = torch.randint(0, len(levels), (len(env_ids),), device=env.device)
        env.sprite_blur_sigma[env_ids] = torch.as_tensor(levels, dtype=torch.float32, device=env.device)[pick]

    if num_variants <= 1:
        env.sprite_aug_id[env_ids] = 0
        return

    if not _aug_hold_per_episode(aug_cfg):
        # The observation function resamples per call; reset value is unused.
        return

    env.sprite_aug_id[env_ids] = torch.randint(
        low=0, high=num_variants, size=(len(env_ids),), dtype=torch.long, device=env.device
    )


def reset_ball_hit_tracking(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
):
    """Reset the ball hit tracking flag for specified environments.

    This should be called on environment reset to clear the one-time collision
    reward tracking, allowing the agent to earn the reward again in the new episode.

    Args:
        env: The environment instance
        env_ids: The environment IDs to reset
    """
    # Initialize the tracking buffer if it doesn't exist
    if not hasattr(env, "ball_hit_this_episode"):
        env.ball_hit_this_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # Reset the flag for the specified environments
    env.ball_hit_this_episode[env_ids] = False


def reset_ball_hit_timer(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
):
    """Reset the ball hit timer for specified environments.

    This should be called on environment reset to clear the timer tracking,
    allowing the timeout termination to work correctly in the new episode.

    Args:
        env: The environment instance
        env_ids: The environment IDs to reset
    """
    # Initialize the timer buffer if it doesn't exist
    if not hasattr(env, "ball_hit_timer"):
        env.ball_hit_timer = torch.full((env.num_envs,), -1.0, dtype=torch.float32, device=env.device)

    # Reset the timer for the specified environments (-1.0 means not hit yet)
    env.ball_hit_timer[env_ids] = -1.0


def ball_hit_timeout(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    timeout: float = 0.5,
    eps: float = 0.017,
    min_relative_vel: float = 0.08,
    min_ball_speed: float = 0.01,
) -> torch.Tensor:
    """Terminate episode after specified timeout following ball hit.

    This function tracks when the ball is hit and terminates the episode
    after the specified timeout duration. The timer starts on first collision
    and counts down using the simulation timestep.

    Args:
        env: The environment instance
        player_cfg: Configuration for the player entity
        ball_cfg: Configuration for the ball entity
        timeout: Time in seconds after ball hit to terminate (default: 0.5)
        eps: Distance threshold for collision detection (default: 0.017)
        min_relative_vel: Minimum relative velocity to count as hit (default: 0.08 m/s)
        min_ball_speed: Minimum ball speed to count as hit (default: 0.01 m/s)

    Returns:
        Boolean tensor indicating which environments should terminate
    """
    # Initialize the timer buffer if it doesn't exist
    if not hasattr(env, "ball_hit_timer"):
        env.ball_hit_timer = torch.full((env.num_envs,), -1.0, dtype=torch.float32, device=env.device)

    # Check for collision
    collision_now = collision_player_ball_bool(env, player_cfg, ball_cfg, eps, min_relative_vel, min_ball_speed)

    # Start timer on first collision (timer == -1.0 means not started)
    not_started = env.ball_hit_timer < 0.0
    env.ball_hit_timer[collision_now & not_started] = 0.0

    # Update timer for environments where ball was hit
    hit_envs = env.ball_hit_timer >= 0.0
    if hit_envs.any():
        env.ball_hit_timer[hit_envs] += env.step_dt

    # Terminate if timeout reached
    should_terminate = env.ball_hit_timer >= timeout

    return should_terminate


def reset_joints_by_absolute(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Reset the robot joints to an absolute position and velocity sampled from the given ranges.

    Unlike reset_joints_by_offset, this function sets the joint state directly without adding
    the default joint position as a bias.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    joint_pos = math_utils.sample_uniform(*position_range, (len(env_ids), len(asset_cfg.joint_ids)), env.device)
    joint_vel = math_utils.sample_uniform(*velocity_range, (len(env_ids), len(asset_cfg.joint_ids)), env.device)

    # clamp joint pos to limits
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids, :]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    # clamp joint vel to limits
    joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids][:, asset_cfg.joint_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids, joint_ids=asset_cfg.joint_ids)


def reset_joints_by_offset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Reset the robot joints with offsets around the default position and velocity by the given ranges.

    This function samples random values from the given ranges and biases the default joint positions and velocities
    by these values. The biased values are then set into the physics simulation.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # get default joint state
    joint_pos = asset.data.default_joint_pos[env_ids].clone()[:, asset_cfg.joint_ids]
    joint_vel = asset.data.default_joint_vel[env_ids].clone()[:, asset_cfg.joint_ids]

    # bias these values randomly
    joint_pos += math_utils.sample_uniform(*position_range, joint_pos.shape, joint_pos.device)
    joint_vel += math_utils.sample_uniform(*velocity_range, joint_vel.shape, joint_vel.device)

    # clamp joint pos to limits
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids, :]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    # clamp joint vel to limits
    joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids][:, asset_cfg.joint_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    # set into the physics simulation
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids, joint_ids=asset_cfg.joint_ids)


def in_goal(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    goal: tuple[float, float, float],
    weight: float | None = None,
) -> torch.Tensor:
    """
    Penalize asset being in goal.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # body_name = asset_cfg.body_names[0]

    # Check if asset located in circle
    cx, cy, r = goal
    asset_pos_rel = asset.data.body_pos_w[:, asset_cfg.body_ids, :].squeeze() - env.scene.env_origins
    bodies_in_goal = (asset_pos_rel[:, 0] - cx) ** 2 + (asset_pos_rel[:, 1] - cy) ** 2 <= r**2

    if weight is not None:
        bodies_in_goal *= weight

    return bodies_in_goal


def ball_in_goal(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    goal: tuple[float, float, float],
    max_ball_vel: float = 2.0,
    weight: float | None = None,
) -> torch.Tensor:
    """
    Penalize asset being in goal.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    # body_name = asset_cfg.name

    # Check if ball located inside goal
    cx, cy, r = goal
    ball_pos_rel = asset.data.root_pos_w - env.scene.env_origins
    ball_in_goal = (ball_pos_rel[:, 0] - cx) ** 2 + (ball_pos_rel[:, 1] - cy) ** 2 <= r**2

    # Check if ball is slower than max_vel_ball
    ball_slow = asset.data.root_lin_vel_w[:, 0] ** 2 + asset.data.root_lin_vel_w[:, 1] ** 2 <= max_ball_vel**2

    if weight is None:
        ball_in_goal = ball_in_goal * ball_slow
    else:
        ball_in_goal = weight * ball_in_goal * ball_slow

    return ball_in_goal


def peg_in_defense_line_with_rebounds(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    opponent_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    weight: float | None = None,
) -> torch.Tensor:
    """
    Rewards the player for blocking direct and rebound shot lines from opponent to ball.
    Includes reflections off the four walls.
    """
    # Positions
    ball_pos = root_xy_pos_w(env, ball_cfg)  # (N, 2)
    opponent_pos = body_xy_pos_w(env, opponent_cfg)  # (N, 2)
    player_pos = body_xy_pos_w(env, player_cfg)  # (N, 2)

    # Only consider when ball in opp half
    ball_in_opp_half = ball_pos[:, 1] > 0.0
    ball_is_close = distance_player_ball(env, player_cfg, ball_cfg) < 0.08

    # Reflect ball across 4 edges
    mirror_balls = [ball_pos]  # start with original ball

    mirror_opponents = [opponent_pos]
    # Reflect across x walls
    mirror_opponents.append(torch.stack([-0.32 - opponent_pos[:, 0], opponent_pos[:, 1]], dim=1))  # left wall
    mirror_opponents.append(torch.stack([0.32 - opponent_pos[:, 0], opponent_pos[:, 1]], dim=1))  # right wall

    mirror_balls.append(torch.stack([-0.32 - ball_pos[:, 0], ball_pos[:, 1]], dim=1))  # left wall
    mirror_balls.append(torch.stack([0.32 - ball_pos[:, 0], ball_pos[:, 1]], dim=1))  # right wall
    # Reflect across y walls ( this is unlikely )
    # mirror_balls.append(torch.stack([ball_pos[:, 0], -0.44 - ball_pos[:, 1]], dim=1))  # bottom wall
    # mirror_balls.append(torch.stack([ball_pos[:, 0], 0.44 - ball_pos[:, 1]], dim=1))   # top wall

    all_rewards = []

    for mirror_ball, mirror_opp in zip(mirror_balls, mirror_opponents):
        vec_ob = mirror_ball - mirror_opp
        vec_op = player_pos - mirror_opp

        # Dot product (batch)
        dot = torch.sum(vec_ob * vec_op, dim=1)
        norm_ob = torch.norm(vec_ob, dim=1)
        norm_op = torch.norm(vec_op, dim=1)

        # Angle (in radians)
        cos_theta = dot / (norm_ob * norm_op + 1e-6)
        angle = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))  # Clamp for numerical stability

        # Smaller angle = better blocking → higher reward
        reward = torch.exp(-1.0 * angle)  # Adjust 5.0 as needed
        all_rewards.append(reward)
    # Take maximum reward across all paths (best alignment)
    final_reward = torch.stack(all_rewards, dim=1).max(dim=1).values

    # Apply ball-in-own-half condition
    final_reward = final_reward * ball_is_close.float() * ball_in_opp_half.float()

    # Apply weight if needed
    if weight is not None:
        final_reward *= weight

    return final_reward


def root_xy_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Asset root position in the environment frame."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]


def root_lin_xy_vel_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Asset root linear velocity in the environment frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_lin_vel_w[:, :2]


def body_xy_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Asset body position in the environment frame"""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_pos_w[:, asset_cfg.body_ids, :2].squeeze(dim=1) - env.scene.env_origins[:, :2]


def shot_over_middle(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg,
    weight: float | None = None,
    direction_sign: float = 1.0,
) -> torch.Tensor:
    ball_pos = root_xy_pos_w(env, ball_cfg)  # shape: (num_envs, 2)
    ball_vel = root_lin_xy_vel_w(env, ball_cfg)  # shape: (num_envs, 2)

    # Detect near center line and moving in the specified direction.
    # direction_sign=1.0 (player): ball moving in +y toward opponent goal.
    # direction_sign=-1.0 (opponent): ball moving in -y toward player goal.
    is_near_center = (ball_pos[:, 1] >= 0.0) & (ball_pos[:, 1] <= 0.02)
    is_moving_forward = ball_vel[:, 1] * direction_sign > 0.1
    if weight is None:
        return (torch.abs(ball_vel[:, 1]) ** 4 * is_near_center * is_moving_forward).float()
    return weight * (torch.abs(ball_vel[:, 1]) ** 4 * is_near_center * is_moving_forward).float()


def body_lin_xy_vel_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].squeeze(dim=1)


def opponent_goal_obs(env: ManagerBasedRLEnv, goal: tuple[float, float]) -> torch.Tensor:
    return torch.Tensor([*goal, 0.0, 0.0]).repeat(env.num_envs, 1)


def goal_position_obs(env: ManagerBasedRLEnv, goal: tuple[float, float]) -> torch.Tensor:
    """Returns the goal XY position as observation (constant for all envs).

    Args:
        env: The environment
        goal: Tuple of (x, y) goal position

    Returns:
        Tensor of shape (num_envs, 2) with goal XY position
    """
    return torch.tensor([goal[0], goal[1]], dtype=torch.float32, device=env.device).unsqueeze(0).repeat(env.num_envs, 1)


def direction_to_ball(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """Returns the direction vector from player to ball (2D)."""
    ball_pos = root_xy_pos_w(env, ball_cfg)
    player_pos = body_xy_pos_w(env, player_cfg)
    return ball_pos - player_pos


def direction_ball_goal(
    env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, goal: tuple[float, float, float]
) -> torch.Tensor:
    """Returns the direction vector from ball to goal center (2D)."""
    cx, cy, r = goal
    ball_pos = root_xy_pos_w(env, ball_cfg)
    return ball_pos - torch.tensor([cx, cy], device=env.device)


def distance_player_ball(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    return torch.sqrt(torch.sum((root_xy_pos_w(env, ball_cfg) - body_xy_pos_w(env, player_cfg)) ** 2, dim=1))


def proximity_player_ball(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """Proximity reward that incentivizes moving towards the ball.

    Uses exponential decay so the gradient is stronger at all distances.
    Returns higher values when closer to the ball.
    """
    dist = distance_player_ball(env, player_cfg, ball_cfg)
    return torch.exp(-10.0 * dist)


def speed(vel: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2)


def ball_speed(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    vel = root_lin_xy_vel_w(env, ball_cfg)
    return speed(vel)


def peg_speed(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg) -> torch.Tensor:
    vel = body_lin_xy_vel_w(env, player_cfg)
    return speed(vel)


def peg_speed_exp(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, sigma: float = 0.3) -> torch.Tensor:
    """Exponential saturation reward for peg speed. Returns ~1.0 when moving, ~0.0 when stationary."""
    vel = body_lin_xy_vel_w(env, player_cfg)
    spd = speed(vel)
    return 1.0 - torch.exp(-spd / sigma)


def difference_speed(env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg):
    vel_ball = root_lin_xy_vel_w(env, ball_cfg)
    vel_player = body_lin_xy_vel_w(env, player_cfg)
    diff = vel_player - vel_ball
    return speed(diff)


def distance_ball_goal(
    env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, goal: tuple[float, float, float]
) -> torch.Tensor:
    cx, cy, r = goal
    ball_pos = root_xy_pos_w(env, ball_cfg)
    return torch.exp(
        -5 * torch.sqrt((ball_pos[:, 0] - cx) ** 2 + (ball_pos[:, 1] - cy) ** 2)
    )  # factor 5 because distances are really small


def distance_player_ball_own_half(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    own_half_sign: float = -1.0,
) -> torch.Tensor:
    ball_pos = root_xy_pos_w(env, ball_cfg)
    # own_half_sign=-1.0 (player): own half is y<0. +1.0 (opponent): own half is y>0.
    ball_in_own_half = ball_pos[:, 1] * own_half_sign > 0.0
    return ball_in_own_half * (
        torch.exp(-5 * distance_player_ball(env, player_cfg, ball_cfg))
    )  # factor 5 because distances are really small


def ball_stationary(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, eps=5e-3) -> torch.Tensor:
    return ball_speed(env, ball_cfg) < eps


def ball_stalled(
    env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, min_speed: float = 0.01, duration_s: float = 2.0
) -> torch.Tensor:
    """True once the ball has moved slower than ``min_speed`` [m/s] for ``duration_s`` without a break: a dead ball.

    Used as a time-out-like termination (training efficiency, ``env.ball_stall``): the game restarts with a new
    kick-off instead of running to the time limit. The per-env counter lives on the env and restarts with every
    episode (``episode_length_buf <= 1``), so the resting ball at kick-off counts from the first step.
    """
    still = ball_speed(env, ball_cfg) < min_speed
    count = getattr(env, "_ball_still_steps", None)
    if count is None or count.shape[0] != env.num_envs:
        count = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    fresh = env.episode_length_buf <= 1
    count = torch.where(still & ~fresh, count + 1, torch.zeros_like(count))
    env._ball_still_steps = count
    return count >= max(1, int(round(float(duration_s) / float(env.step_dt))))


def _ball_rest_disp(env, ball_cfg, window: int, disp_m: float, touch_m: float) -> torch.Tensor:
    """Dead ball by displacement (env.ball_stall.displacement, 2026-11-18): True where, over the last ``window`` env
    steps of this game, the ball stayed within ``disp_m`` of where it is now and no peg centre came within ``touch_m``
    of the ball centre. Replaces the speed test: with the table tilt a resting ball creeps above min_speed, so the
    speed rule almost never fired. Updated once per env step whichever term asks first."""
    stamp = int(env.common_step_counter)
    if getattr(env, "_ball_disp_stamp", None) != stamp:
        pos = root_xy_pos_w(env, ball_cfg)
        n_env = env.num_envs
        hist = getattr(env, "_ball_hist", None)
        if hist is None or hist.shape[0] != n_env or hist.shape[1] != window:
            hist = pos[:, None, :].repeat(1, window, 1)
            n = torch.zeros(n_env, dtype=torch.int32, device=env.device)
            since = torch.zeros(n_env, dtype=torch.int32, device=env.device)
        else:
            n, since = env._ball_hist_n, env._ball_since_touch
        fresh = env.episode_length_buf <= 1
        hist = torch.where(fresh[:, None, None], pos[:, None, :].expand(-1, window, -1), torch.cat([hist[:, 1:], pos[:, None, :]], 1))
        n = torch.where(fresh, torch.ones_like(n), (n + 1).clamp(max=window))
        ids = getattr(env, "_dead_ball_peg_ids", None)
        if ids is None:
            klask = env.scene["klask"]
            ids = [klask.find_bodies(["Peg_1"])[0][0], klask.find_bodies(["Peg_2"])[0][0]]
            env._dead_ball_peg_ids = ids
        pegs = env.scene["klask"].data.body_pos_w[:, ids, :2] - env.scene.env_origins[:, None, :2]
        touch = ((pegs - pos[:, None, :]).norm(dim=-1) < float(touch_m)).any(-1)
        since = torch.where(fresh | touch, torch.zeros_like(since), (since + 1).clamp(max=window))
        far = (hist - pos[:, None, :]).norm(dim=-1).max(1).values
        env._ball_dead = (n >= window) & (since >= window) & (far < float(disp_m))
        env._ball_hist, env._ball_hist_n, env._ball_since_touch = hist, n, since
        env._ball_disp_stamp = stamp
    return env._ball_dead


def _ball_rest_update(env, ball_cfg, min_speed: float, duration_s: float, disp_m: float = 0.0,
                      touch_m: float = 0.0175) -> torch.Tensor:
    """Dead-ball rule (2026-11-06): the rest counter, updated once per env step whichever term asks first; True = at rest for duration_s.
    disp_m > 0 (2026-11-18): the displacement test of _ball_rest_disp instead of the speed test."""
    if float(disp_m) > 0.0:
        return _ball_rest_disp(env, ball_cfg, max(1, int(round(float(duration_s) / float(env.step_dt)))), disp_m, touch_m)
    stamp = int(env.common_step_counter)
    if getattr(env, "_ball_rest_stamp", None) != stamp:
        still = ball_speed(env, ball_cfg) < min_speed
        count = getattr(env, "_ball_still_steps", None)
        if count is None or count.shape[0] != env.num_envs:
            count = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        fresh = env.episode_length_buf <= 1
        env._ball_still_steps = torch.where(still & ~fresh, count + 1, torch.zeros_like(count))
        env._ball_rest_stamp = stamp
    return env._ball_still_steps >= max(1, int(round(float(duration_s) / float(env.step_dt))))


def _ball_rest_exempt(env, ball_cfg, midline_exempt_m: float, goal_exempt_m: float, goal_y: float) -> torch.Tensor:
    """True where neither player can fairly be blamed: the strip along the midline, or close to the hole of the half the ball is in."""
    ball = env.scene[ball_cfg.name]
    xy = ball.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    near_mid = xy[:, 1].abs() < midline_exempt_m
    near_goal = torch.hypot(xy[:, 0], xy[:, 1].abs() - abs(float(goal_y))) < goal_exempt_m
    return near_mid | near_goal


def ball_rest_timeout(env, ball_cfg, min_speed: float = 0.01, duration_s: float = 2.0, midline_exempt_m: float = 0.015,
                      goal_exempt_m: float = 0.06, goal_y: float = 0.17, disp_m: float = 0.0,
                      touch_m: float = 0.0175) -> torch.Tensor:
    """Ball at rest in an exempt spot: ends the game as a time-out, no reward, not terminal (the old ball_stall)."""
    rest = _ball_rest_update(env, ball_cfg, min_speed, duration_s, disp_m, touch_m)
    return rest & _ball_rest_exempt(env, ball_cfg, midline_exempt_m, goal_exempt_m, goal_y)


def ball_rest_in_half(env, ball_cfg, half_sign: float, min_speed: float = 0.01, duration_s: float = 2.0, midline_exempt_m: float = 0.015,
                      goal_exempt_m: float = 0.06, goal_y: float = 0.17, disp_m: float = 0.0,
                      touch_m: float = 0.0175) -> torch.Tensor:
    """Ball at rest for duration_s in the half with y * half_sign > 0, not in an exempt spot. The player of that half loses (terminal).
    The half is taken from the ball's position now (the end of the window)."""
    rest = _ball_rest_update(env, ball_cfg, min_speed, duration_s, disp_m, touch_m)
    ball = env.scene[ball_cfg.name]
    y = ball.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return rest & ~_ball_rest_exempt(env, ball_cfg, midline_exempt_m, goal_exempt_m, goal_y) & (y * float(half_sign) > 0)


def dead_ball_reward(env, half_sign: float) -> torch.Tensor:
    """1 where the termination term for that half fired this step (termination runs before reward in the env step), else 0."""
    term = "dead_ball_lost" if float(half_sign) < 0 else "dead_ball_won"
    tm = env.termination_manager
    if term not in tm.active_terms:
        return torch.zeros(env.num_envs, device=env.device)
    return tm.get_term(term).float()


def random_time_out(env: ManagerBasedRLEnv, min_s: float = 10.0, max_s: float = 40.0) -> torch.Tensor:
    """Time limit drawn per episode, uniformly in [min_s, max_s] seconds (env.random_episode_length, 2026-10-27).

    The real rallies on the 5-bar rig last 18-42 s while the sim's games stopped at 10 s (sim-to-real report
    2026-10-26, T4). The per-env limit lives on the env and is redrawn with every episode
    (``episode_length_buf <= 1``), as ``ball_stalled``'s counter; set the env's episode_length_s to at least max_s.
    """
    lo = max(1, int(round(float(min_s) / float(env.step_dt))))
    hi = max(lo, int(round(float(max_s) / float(env.step_dt))))
    limit = getattr(env, "_random_episode_limit", None)
    if limit is None or limit.shape[0] != env.num_envs:
        limit = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    draw = (env.episode_length_buf <= 1) | (limit == 0)
    if draw.any():
        limit = limit.clone()
        limit[draw] = torch.randint(lo, hi + 1, (int(draw.sum()),), device=env.device)
    env._random_episode_limit = limit
    return env.episode_length_buf >= limit


def collision_player_ball(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    eps=0.017,
) -> torch.Tensor:
    return (distance_player_ball(env, player_cfg, ball_cfg) < eps) * torch.exp(
        -0.1 / difference_speed(env, player_cfg, ball_cfg)
    )


def collision_player_ball_bool(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    eps: float = 0.017,
    min_relative_vel: float = 0.08,
    min_ball_speed: float = 0.01,
) -> torch.Tensor:
    """Returns True (bool) if player is colliding with ball.

    Requires both proximity AND relative velocity to detect actual hits,
    preventing false positives from "hovering near the ball".

    Args:
        env: The environment instance
        player_cfg: Configuration for the player entity
        ball_cfg: Configuration for the ball entity
        eps: Distance threshold for collision detection (default: 0.017)
        min_relative_vel: Minimum relative velocity to count as hit (default: 0.08 m/s)
        min_ball_speed: Minimum ball speed to count as hit (default: 0.01 m/s)
    Returns:
        Boolean tensor indicating collision
    """
    dist = distance_player_ball(env, player_cfg, ball_cfg)
    rel_vel = difference_speed(env, player_cfg, ball_cfg)
    ball_vel = ball_speed(env, ball_cfg)
    return (dist < eps) & (rel_vel > min_relative_vel) & (ball_vel > min_ball_speed)


def collision_player_ball_simple(
    env: ManagerBasedRLEnv, player_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg, eps: float = 0.017
) -> torch.Tensor:
    dist = distance_player_ball(env, player_cfg, ball_cfg)
    return (dist < eps).float()


def collision_player_ball_time_decay(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    eps: float = 0.017,
    min_relative_vel: float = 0.08,
    min_ball_speed: float = 0.01,
    decay_type: str = "linear",
    decay_rate: float = 5.0,
) -> torch.Tensor:
    """Returns collision reward that decays with episode progress.

    Rewards faster ball contact - the earlier in the episode the collision happens,
    the higher the reward. Supports both linear and exponential decay.

    IMPORTANT: This reward is given ONLY ONCE per episode. After the first collision,
    subsequent collisions give zero reward. This prevents reward exploitation from
    repeated ball touches.

    Decay modes:
    - "linear": reward = collision * (1 - progress)
      - At t=0%: multiplier = 1.0
      - At t=50%: multiplier = 0.5
      - At t=100%: multiplier = 0.0

    - "exponential": reward = collision * exp(-decay_rate * progress)
      - Maintains higher rewards early, then drops quickly
      - With decay_rate=5.0:
        - At t=0%: multiplier = 1.0
        - At t=50%: multiplier = 0.08
        - At t=100%: multiplier = 0.007
      - Higher decay_rate = steeper drop

    Args:
        env: The environment instance
        player_cfg: Configuration for the player entity
        ball_cfg: Configuration for the ball entity
        eps: Distance threshold for collision detection (default: 0.017)
        min_relative_vel: Minimum relative velocity to count as hit (default: 0.08 m/s)
        min_ball_speed: Minimum ball speed to count as hit (default: 0.01 m/s)
        decay_type: Type of decay - "linear" or "exponential" (default: "linear")
        decay_rate: Rate of exponential decay (only used if decay_type="exponential", default: 5.0)

    Returns:
        Time-decayed collision reward (0.0 to 1.0 range before weight scaling)
        Returns 0.0 if collision already happened this episode.
    """
    # Initialize the tracking buffer if it doesn't exist
    if not hasattr(env, "ball_hit_this_episode"):
        env.ball_hit_this_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # Check if collision occurred (with improved detection)
    collision_now = collision_player_ball_bool(env, player_cfg, ball_cfg, eps, min_relative_vel, min_ball_speed)

    # Only reward if collision AND not yet rewarded this episode
    should_reward = collision_now & (~env.ball_hit_this_episode)

    # Calculate episode progress (0.0 at start, 1.0 at max_episode_length)
    progress = env.episode_length_buf.float() / env.max_episode_length

    # Apply decay based on type
    if decay_type == "linear":
        # Linear decay: reward is highest at start, zero at end
        time_multiplier = 1.0 - progress
    elif decay_type == "exponential":
        # Exponential decay: maintains higher rewards early, then drops quickly
        time_multiplier = torch.exp(-decay_rate * progress)
    else:
        raise ValueError(f"Invalid decay_type '{decay_type}'. Must be 'linear' or 'exponential'.")

    # Mark environments that had collision (for future timesteps)
    env.ball_hit_this_episode |= collision_now

    return should_reward.float() * time_multiplier


def termination_reward_time_decay(
    env: ManagerBasedRLEnv,
    termination_term: str,
    decay_type: str = "linear",
    decay_rate: float = 5.0,
) -> torch.Tensor:
    """Returns a time-decayed reward when a specific termination condition is triggered.

    This function provides DETERMINISTIC reward-termination coupling by reading the
    termination signal directly from the termination manager. This guarantees that:
    1. The reward is given if and only if the termination occurred
    2. No race conditions or floating-point discrepancies between reward and termination checks

    NOTE: In IsaacLab's step() function, terminations are computed BEFORE rewards,
    so env.termination_manager contains the current step's termination results.

    Decay modes:
    - "linear": reward = terminated * (1 - progress)
      - At t=0%: multiplier = 1.0
      - At t=50%: multiplier = 0.5
      - At t=100%: multiplier = 0.0

    - "exponential": reward = terminated * exp(-decay_rate * progress)
      - Maintains higher rewards early, then drops quickly

    Args:
        env: The environment instance
        termination_term: Name of the termination term to check (e.g., "ball_hit")
        decay_type: Type of decay - "linear" or "exponential" (default: "linear")
        decay_rate: Rate of exponential decay (only used if decay_type="exponential", default: 5.0)

    Returns:
        Time-decayed reward tensor (0.0 to 1.0 range before weight scaling)

    Raises:
        ValueError: If termination_term is not found in the termination manager
    """
    # Get the termination signal directly from the termination manager
    # This ensures perfect synchronization between termination and reward
    term_manager = env.termination_manager

    if termination_term not in term_manager.active_terms:
        available_terms = term_manager.active_terms
        raise ValueError(f"Termination term '{termination_term}' not found. Available terms: {available_terms}")

    # Get the boolean termination signal for this specific term using the proper API
    terminated = term_manager.get_term(termination_term)

    # Calculate episode progress (0.0 at start, 1.0 at max_episode_length)
    progress = env.episode_length_buf.float() / env.max_episode_length

    # Apply decay based on type
    if decay_type == "linear":
        time_multiplier = 1.0 - progress
    elif decay_type == "exponential":
        time_multiplier = torch.exp(-decay_rate * progress)
    else:
        raise ValueError(f"Invalid decay_type '{decay_type}'. Must be 'linear' or 'exponential'.")

    return terminated.float() * time_multiplier


def ball_in_own_half(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, own_half_sign: float = -1.0):
    ball_pos = root_xy_pos_w(env, ball_cfg)
    # own_half_sign=-1.0 (player): own half is y<0. +1.0 (opponent): own half is y>0.
    return 1.0 * (ball_pos[:, 1] * own_half_sign > 0.0)


def distance_to_wall(
    env: ManagerBasedRLEnv,
    player_cfg: SceneEntityCfg,
    y_pos_limit: tuple | None = None,
) -> torch.Tensor:
    if y_pos_limit is None:
        y_pos_limit = KLASK_PARAMS["joint_y1_pos_limit"]
    player_pos = body_xy_pos_w(env, player_cfg)
    device = player_pos.device
    cost = torch.zeros(player_pos.shape[0], device=device)

    x_edge = player_pos[:, 0] < 0.03 + torch.tensor(KLASK_PARAMS["joint_x_pos_limit"][0])
    distance = player_pos[:, 0] - torch.tensor(KLASK_PARAMS["joint_x_pos_limit"][0])
    cost += x_edge * torch.exp(-5 * distance)

    x_edge = torch.tensor(KLASK_PARAMS["joint_x_pos_limit"][1]) - player_pos[:, 0] < 0.03
    distance = torch.tensor(KLASK_PARAMS["joint_x_pos_limit"][1]) - player_pos[:, 0]
    cost += x_edge * torch.exp(-5 * distance)

    y_edge = player_pos[:, 1] - torch.tensor(y_pos_limit[0]) < 0.03
    distance = player_pos[:, 1] - torch.tensor(y_pos_limit[0])
    cost += y_edge * torch.exp(-5 * distance)

    y_edge = torch.tensor(y_pos_limit[1]) - player_pos[:, 1] < 0.03
    distance = torch.tensor(y_pos_limit[1]) - player_pos[:, 1]
    cost += y_edge * torch.exp(-5 * distance)

    return 1.0 * (cost)


def angle_ball_goal(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg,
    player_cfg: SceneEntityCfg,
    goal: tuple[float, float, float],
) -> torch.Tensor:
    ball_pos = root_xy_pos_w(env, ball_cfg)
    player_pos = body_xy_pos_w(env, player_cfg)
    cx, cy, r = goal
    goal_pos = torch.tensor([cx, cy], device=player_pos.device)  # shape (2,)

    # Vectors from player to goal and ball
    vec_to_goal = goal_pos - player_pos  # shape (N, 2)
    vec_to_ball = ball_pos - player_pos  # shape (N, 2)

    # Dot product between the vectors
    dot = torch.sum(vec_to_goal * vec_to_ball, dim=1)  # shape (N,)

    # Norms (magnitudes)
    norm_goal = torch.norm(vec_to_goal, dim=1)  # shape (N,)
    norm_ball = torch.norm(vec_to_ball, dim=1)  # shape (N,)

    # Cosine of angle
    cos_theta = dot / (norm_goal * norm_ball + 1e-8)  # avoid division by zero
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)  # numerical stability

    # Angle in radians
    angle_rad = torch.acos(cos_theta)
    return angle_rad.unsqueeze(-1)


def angle_ball_opp(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg,
    player_1_cfg: SceneEntityCfg,
    player_2_cfg: SceneEntityCfg,
) -> torch.Tensor:
    ball_pos = root_xy_pos_w(env, ball_cfg)
    player_pos = body_xy_pos_w(env, player_1_cfg)
    opponent_pos = body_xy_pos_w(env, player_2_cfg)
    vec_opp_to_ball = ball_pos - player_pos  # (N, 2)

    # Vector from ball to player
    vec_ball_to_player = opponent_pos - player_pos  # (N, 2)

    # Dot product and norms
    dot = torch.sum(vec_opp_to_ball * vec_ball_to_player, dim=1)  # (N,)
    norm1 = torch.norm(vec_opp_to_ball, dim=1)  # (N,)
    norm2 = torch.norm(vec_ball_to_player, dim=1)  # (N,)

    # Cosine and angle
    cos_theta = dot / (norm1 * norm2 + 1e-8)  # Avoid division by zero
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)  # Clamp for numerical stability
    angle_rad = torch.acos(cos_theta)  # (N,)

    return angle_rad.unsqueeze(-1)


def distance_to_goal(env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, goal: tuple) -> torch.Tensor:
    """
    Compute Euclidean distance from ball to goal center.

    Args:
        env: simulation environment
        ball_cfg: config for ball entity
        goal: (cx, cy, r) goal center and radius

    Returns:
        torch.Tensor of shape (N,) with distances
    """
    ball_pos = root_xy_pos_w(env, ball_cfg)  # (N, 2)
    goal_pos = torch.tensor(goal[:2], device=ball_pos.device)  # (2,)
    dist = torch.norm(ball_pos - goal_pos, dim=1)  # (N,)
    return dist.unsqueeze(-1)


def distance_ball_to_player(
    env: ManagerBasedRLEnv, ball_cfg: SceneEntityCfg, player_cfg: SceneEntityCfg
) -> torch.Tensor:
    """
    Compute Euclidean distance from ball to player.

    Args:
        env: simulation environment
        ball_cfg: config for ball entity
        player_cfg: config for player entity

    Returns:
        torch.Tensor of shape (N,) with distances
    """
    ball_pos = root_xy_pos_w(env, ball_cfg)  # (N, 2)
    player_pos = body_xy_pos_w(env, player_cfg)  # (N, 2)
    dist = torch.norm(ball_pos - player_pos, dim=1)  # (N,)
    return dist.unsqueeze(-1)


def action_rate_cap_saturation(
    env: ManagerBasedRLEnv,
    action_dims: tuple[int, ...] = (0, 1),
) -> torch.Tensor:
    """P3: per-step fraction of dims demanding more accel than the rate cap allows.

    Reads the saturation flag tensor exposed by `VelocityScaleWrapper`.
    `action_dims`: (0, 1) for the player perspective, (2, 3) for the opponent.
    Returns (num_envs,) in [0, 1].
    """
    sat = getattr(env, "_action_rate_cap_saturation", None)
    if sat is None:
        return torch.zeros(env.num_envs, device=env.device)
    return sat[:, list(action_dims)].float().mean(dim=-1)


def action_delta_l2(
    env: ManagerBasedRLEnv,
    action_dims: tuple[int, ...] = (0, 1),
) -> torch.Tensor:
    """PA: ‖a_t − a_{t−1}‖² over this side's dims (mean across the two dims)."""
    da = getattr(env, "_action_delta", None)
    if da is None:
        return torch.zeros(env.num_envs, device=env.device)
    return da[:, list(action_dims)].pow(2).mean(dim=-1)


def action_smooth_hinge(
    env: ManagerBasedRLEnv,
    action_dims: tuple[int, ...] = (0, 1),
) -> torch.Tensor:
    """PB: relu(|Δa| / max_dv_norm − 1)² — zero inside the rate-cap envelope, quadratic outside.

    `max_dv_norm = max_acceleration · step_dt / max_velocity` is set by
    `VelocityScaleWrapper`. Returns 0 if rate limiting is disabled.
    """
    da = getattr(env, "_action_delta", None)
    norm = getattr(env, "_action_max_dv_norm", None)
    if isinstance(norm, torch.Tensor):  # per-column limits (VelocityScaleWrapper, seats on different hardware)
        norm = norm[list(action_dims)]
        if da is None or bool((norm <= 0.0).any()):
            return torch.zeros(env.num_envs, device=env.device)
    elif da is None or norm is None or norm <= 0.0:
        return torch.zeros(env.num_envs, device=env.device)
    excess = (da[:, list(action_dims)].abs() / norm - 1.0).clamp(min=0.0)
    return excess.pow(2).mean(dim=-1)


def reset_ball_outside_midline_band(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    pose_range: dict,
    velocity_range: dict,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    min_abs_y: float = 0.03,
):
    """Like ``reset_root_state_uniform`` for the ball, but its start y is drawn uniformly from
    min_abs_y <= |y| <= max(|y range|) on a random side of the midline (2026-10-07). A ball within
    ~1.3 cm of the midline cannot be reached by either peg (joint limits + collision-avoidance
    clearance), and up to ~3 cm only at crawling speed: such starts made 9-15% of games dead."""
    asset: RigidObject = env.scene[asset_cfg.name]
    root_states = asset.data.default_root_state[env_ids].clone()
    n = len(env_ids)
    x_lo, x_hi = pose_range.get("x", (0.0, 0.0))
    y_lo, y_hi = pose_range.get("y", (0.0, 0.0))
    z_lo, z_hi = pose_range.get("z", (0.0, 0.0))
    y_max = max(abs(y_lo), abs(y_hi))
    if not 0.0 <= min_abs_y < y_max:
        raise ValueError(f"min_abs_y={min_abs_y} must be in [0, {y_max})")
    dev = asset.device
    x = torch.empty(n, device=dev).uniform_(x_lo, x_hi)
    y = torch.empty(n, device=dev).uniform_(min_abs_y, y_max) * (torch.randint(0, 2, (n,), device=dev) * 2 - 1)
    z = torch.empty(n, device=dev).uniform_(z_lo, z_hi)
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + torch.stack([x, y, z], dim=-1)
    vel_list = [velocity_range.get(k, (0.0, 0.0)) for k in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(vel_list, device=dev)
    velocities = root_states[:, 7:13] + math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=dev)
    asset.write_root_pose_to_sim(torch.cat([positions, root_states[:, 3:7]], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)
