"""Dreamer-compatible self-play wrapper for KLASK.

This wrapper replaces the random opponent with a frozen copy of the training
agent.  It maintains its own RSSM state for the opponent so that the opponent
can act autoregressively just like the player.

The opponent weights are only updated when the agent's rolling win-rate
exceeds a configurable threshold (``update_score``), mirroring the
``SelfPlayManager`` logic from rl_games.

Usage in ``train_dreamer.py``::

    wrapper = DreamerSelfPlayWrapper(isaac_env, update_score=0.7)
    # ... later, after the Dreamer agent is created:
    wrapper.set_opponent(agent)

Call ``wrapper.maybe_update_opponent(agent)`` periodically (e.g. at
evaluation time).  It will only copy weights when the score threshold is
exceeded.

Scheduled opponents (controlled opponent-switch experiments) replace the
score-gated update: ``load_opponent_agent`` installs an external frozen Dreamer
snapshot, ``use_ppo_opponent`` a frozen rl_games PPO policy, and
``set_schedule_phase`` tags every stored transition with ``opp_phase``.
"""

import copy
from collections import deque

import gymnasium as gym
import torch
from gymnasium import Wrapper


class DreamerSelfPlayWrapper(Wrapper):
    """Gymnasium wrapper: opponent actions come from a frozen Dreamer agent.

    The wrapper:
      - Halves the action space (player only, opponent is internal).
      - Mirrors the ``"opponent"`` observation for the opponent agent.
      - On ``step()``, runs the opponent through its own encoder → RSSM → actor
        and concatenates the actions.
      - On ``reset()`` or episode-done, re-initialises the opponent RSSM state.
      - Tracks episode outcomes (+1 win, -1 loss, 0 draw) in a rolling buffer
        and gates opponent weight updates on the mean score exceeding a threshold.

    Parameters
    ----------
    env : gymnasium.Env
        The KLASK environment (after actuator / curriculum / termination wrappers).
    eval_mode : bool
        If True the opponent always uses the mode of the action distribution
        (deterministic); otherwise it samples (stochastic).
    update_score : float
        Mean-score threshold that must be exceeded before the opponent's weights
        are updated.  Matches ``self_play_config.update_score`` in rl_games.
    games_to_track : int
        Size of the rolling window used to compute the mean score.
        Matches ``games_to_track`` in rl_games.
    """

    def __init__(
        self,
        env,
        eval_mode: bool = False,
        update_score: float = 0.7,
        games_to_track: int = 4096,
        compile: bool = False,
        opponent_action_method: str | None = None,
        emit_latents: bool = True,
        explore_rho: float = 0.0,
    ):
        super().__init__(env)
        self._eval_mode = eval_mode
        # AR(1) exploration noise of the opponent's sampled actions (as model.explore_noise for the learner;
        # 0 = white noise). State per env, restarted at the opponent's episode starts.
        self._explore_rho = float(explore_rho)
        self._opp_noise = None
        self._opp_noise_reset = None
        self._compile = compile
        # Store the opponent's RSSM state in replay (opp_stoch/opp_deter). Not needed
        # when imagination recomputes it (option A) or uses a learned opponent model.
        self._emit_latents = bool(emit_latents)
        assert opponent_action_method in (None, "zero", "random"), (
            f"opponent_action_method must be one of None, 'zero', 'random'; got {opponent_action_method!r}"
        )
        self._opponent_action_method = opponent_action_method

        # --- Halve the action space (player only) ---
        # 4 columns = velocity commands (2 per player); 8 = position + velocity actions (PositionVelocityActionWrapper).
        if hasattr(self.env.unwrapped, "single_action_space"):
            original_space = self.env.unwrapped.single_action_space
            if hasattr(original_space, "shape") and original_space.shape[0] in (4, 8):
                half = original_space.shape[0] // 2
                self.env.unwrapped._klask_original_single_action_space = original_space
                self.env.unwrapped.single_action_space = gym.spaces.Box(
                    low=original_space.low[:half],
                    high=original_space.high[:half],
                    dtype=original_space.dtype,
                )

        # --- Score tracking (mirrors rl_games SelfPlayManager) ---
        self._update_score = update_score
        self._games_to_track = games_to_track
        self._score_buffer: deque[float] = deque(maxlen=games_to_track)
        # Pre-fill with zeros so we don't get a premature update from
        # a small sample — same approach as KlaskRlAlgoObserver.
        for _ in range(games_to_track):
            self._score_buffer.append(0.0)

        # Opponent state — populated by ``set_opponent()``.
        # _opponent_{enc,rssm,actor} are the inference-facing modules (may be
        # torch.compile-wrapped).  _opponent_{enc,rssm,actor}_orig are always
        # the raw nn.Module instances used for in-place weight updates.
        self._opponent_encoder = None
        self._opponent_rssm = None
        self._opponent_actor = None
        self._opponent_encoder_orig = None
        self._opponent_rssm_orig = None
        self._opponent_actor_orig = None
        self._opp_stoch = None
        self._opp_deter = None
        self._opp_prev_action = None
        self._device = None
        self._opp_is_first = None
        self._opp_pending_first = None
        # Scheduled-opponent state (unused in ordinary self-play).
        self._schedule_phase = None
        self._ppo_opponent = None
        self._pending_ppo_opponent = None
        self._last_opponent_obs = None

    # ------------------------------------------------------------------
    # Public API called from the training script
    # ------------------------------------------------------------------

    def set_opponent(self, agent, device=None):
        """Initialise the opponent from a Dreamer agent (deep-copies weights).

        Must be called once after the agent has been created and moved to device.

        Parameters
        ----------
        agent : Dreamer
            The training agent to copy weights from.
        device : torch.device | str | None
            Device for the opponent networks.  Defaults to ``agent.device``
            (sim_device) which is correct for multi-GPU splits where the
            opponent runs alongside the simulation.
        """
        self._device = torch.device(device) if device is not None else agent.device
        self._copy_weights(agent)
        num_envs = self.env.unwrapped.num_envs
        self._reset_opponent_state(num_envs)

    def update_opponent(self, agent):
        """Unconditionally copy the current training agent weights."""
        self._copy_weights(agent)

    def load_opponent_state(self, state):
        """Install opponent weights from ``{"encoder", "rssm", "actor": state_dict}``
        (a PFSP pool snapshot) in place and restart the opponent RSSM state."""
        self._opponent_encoder_orig.load_state_dict(state["encoder"])
        self._opponent_rssm_orig.load_state_dict(state["rssm"])
        self._opponent_actor_orig.load_state_dict(state["actor"])
        self._ppo_opponent = None
        self._pending_ppo_opponent = None
        self._restart_opponent_rssm()

    @property
    def opponent_encoder(self):
        """The uncompiled opponent encoder (option-A imagination recompute)."""
        return self._opponent_encoder_orig

    def load_opponent_agent(self, agent, device=None):
        """Install a frozen external Dreamer agent (e.g. a loaded snapshot) as opponent.

        The first call defines the opponent network architecture; later calls
        must pass agents with identical shapes. Deactivates a PPO opponent and
        restarts the opponent RSSM state in every environment.
        """
        if self._device is None:
            self._device = torch.device(device) if device is not None else agent.device
        self._copy_weights(agent)
        self._ppo_opponent = None
        self._pending_ppo_opponent = None
        self._restart_opponent_rssm()

    def use_ppo_opponent(self, opponent):
        """Act with a frozen rl_games PPO player reading the 20-dim ``opponent`` group.

        The Dreamer opponent networks are kept (they still serve as the
        imagination opponent) but are not stepped while PPO is active.
        Activation happens as soon as an opponent observation is available
        (immediately after any reset() or step(); otherwise at the next one).
        """
        if getattr(opponent, "is_rnn", False):
            raise ValueError("Scheduled PPO opponents must be feed-forward")
        self._pending_ppo_opponent = opponent
        self._activate_pending_ppo()

    def _activate_pending_ppo(self):
        if self._pending_ppo_opponent is None or self._last_opponent_obs is None:
            return
        opponent = self._pending_ppo_opponent
        opponent.has_batch_dimension = True
        # rl_games batch-size handshake on a real opponent observation.
        _ = opponent.get_batch_size(self._last_opponent_obs, 1)
        self._ppo_opponent = opponent
        self._pending_ppo_opponent = None

    @property
    def ppo_active(self) -> bool:
        return self._ppo_opponent is not None or self._pending_ppo_opponent is not None

    def set_schedule_phase(self, phase):
        """Tag subsequent transitions with ``obs["opp_phase"]`` (None disables the tag)."""
        self._schedule_phase = None if phase is None else int(phase)

    def reset_scores(self):
        """Empty the score window (no zero prefill): the mean then covers only
        games played against the current opponent."""
        self._score_buffer.clear()

    @property
    def games_tracked(self) -> int:
        return len(self._score_buffer)

    def maybe_update_opponent(self, agent, logger=None, train_step=None):
        """Update opponent weights only if the mean score exceeds the threshold.

        Returns True if the update was performed.
        """
        mean_score = self.mean_score
        if logger is not None and train_step is not None:
            logger.scalar("selfplay/mean_score", mean_score)
        if mean_score > self._update_score:
            self._copy_weights(agent)
            # Reset the score buffer after updating so the agent must
            # re-establish dominance against the stronger opponent.
            self._score_buffer.clear()
            for _ in range(self._games_to_track):
                self._score_buffer.append(0.0)
            print(
                f"[step {train_step}] Self-play opponent updated (mean_score={mean_score:.3f} > {self._update_score})"
            )
            if logger is not None and train_step is not None:
                logger.scalar("selfplay/opponent_updated", 1.0)
            return True
        print(
            f"[step {train_step}] Self-play opponent NOT updated (mean_score={mean_score:.3f} <= {self._update_score})"
        )
        if logger is not None and train_step is not None:
            logger.scalar("selfplay/opponent_updated", 0.0)
        return False

    @property
    def mean_score(self) -> float:
        """Current rolling mean score (higher = agent is winning more)."""
        if len(self._score_buffer) == 0:
            return 0.0
        return sum(self._score_buffer) / len(self._score_buffer)

    @property
    def opponent_networks(self):
        """Return (rssm, actor) references for imagination self-play.

        Returns the uncompiled originals so that weight updates via
        ``load_state_dict`` propagate to all consumers automatically.
        """
        return self._opponent_rssm_orig, self._opponent_actor_orig

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        self._last_opponent_obs = obs.get("opponent") if isinstance(obs, dict) else None
        self._activate_pending_ppo()
        if self._opponent_encoder is not None:
            num_envs = self.env.unwrapped.num_envs
            self._reset_opponent_state(num_envs)
            self._opp_is_first = torch.ones(num_envs, dtype=torch.bool, device=self._device)
            self._opp_pending_first = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        return obs, info

    def step(self, action, *args, **kwargs):
        self._activate_pending_ppo()
        if self._ppo_opponent is not None:
            with torch.no_grad():
                ppo_obs = self._ppo_opponent.obs_to_torch(self._last_opponent_obs)
                # Clone: rl_games may reuse its output buffer on the next call.
                opponent_actions = self._ppo_opponent.get_action(ppo_obs, True).clone()
        elif self._opponent_encoder is None:
            # No opponent loaded yet — fall back to random actions.
            opponent_actions = 2 * torch.rand_like(action) - 1
        else:
            opponent_actions = self._get_opponent_action()

        full_action = torch.cat([action, opponent_actions], dim=1)
        obs, reward, terminated, truncated, info = self.env.step(full_action, *args, **kwargs)

        # Expose opponent actions so they can be stored in the replay buffer.
        # The PLAYER-side override (opponent slot in player's RSSM prev_action)
        # is applied in evaluate_dreamer.py so it works for any opponent type.
        obs["opponent_action"] = opponent_actions

        # Update opponent RSSM state with the new opponent observation.
        done = terminated | truncated
        self._last_opponent_obs = obs.get("opponent")
        if self._ppo_opponent is not None:
            # PPO opponent: no opponent latent exists. Store zeros (the RSSM
            # initial state) so every replay row keeps the same layout.
            if self._opp_stoch is not None and self._emit_latents:
                obs["opp_stoch"] = torch.zeros_like(self._opp_stoch)
                obs["opp_deter"] = torch.zeros_like(self._opp_deter)
        elif self._opponent_encoder is not None:
            # Build 4D prev_action for the opponent's RSSM when opponent_separation is on.
            # From the opponent's perspective: [opp_action, player_action].
            if self._opponent_rssm._act_dim > opponent_actions.shape[-1]:
                if self._opponent_action_method is not None:
                    player_slot = self._override_inter_agent_action(action)
                else:
                    player_slot = action
                self._opp_prev_action = torch.cat([opponent_actions, player_slot], dim=-1)
                if self._opponent_rssm._act_dim == self._opp_prev_action.shape[-1] + 1:
                    # D-RSSM-drop snapshot: availability bit (0 when the slot is overridden with zeros).
                    known = 0.0 if self._opponent_action_method == "zero" else 1.0
                    self._opp_prev_action = torch.cat(
                        [self._opp_prev_action, torch.full_like(self._opp_prev_action[..., :1], known)], dim=-1
                    )
            obs_for_encode = self._with_terminal_opponent_obs(obs, info)
            if self._opp_is_first is None:
                num_envs = self.env.unwrapped.num_envs
                self._opp_is_first = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
                self._opp_pending_first = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
            is_first = (self._opp_is_first | self._opp_pending_first).unsqueeze(-1)
            self._encode_opponent_obs(obs_for_encode, is_first)
            self._opp_noise_reset = is_first.reshape(-1).bool()
            self._opp_is_first.zero_()
            self._opp_pending_first.copy_(done.to(torch.bool))
            # Expose post-observation opponent RSSM state for buffer storage.
            if self._emit_latents:
                obs["opp_stoch"] = self._opp_stoch.clone()
                obs["opp_deter"] = self._opp_deter.clone()
        if self._schedule_phase is not None:
            obs["opp_phase"] = torch.full(
                (done.shape[0], 1), float(self._schedule_phase), dtype=torch.float32, device=done.device
            )

        # --- Track episode outcomes for score-gated updates ---
        if done.any():
            self._record_episode_scores(done)

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _copy_weights(self, agent):
        """Copy encoder, RSSM, and actor weights from the training agent.

        First call: deep-copies the modules to create correctly-shaped tensors
        on the right device, then optionally wraps them with torch.compile for
        faster inference.

        Subsequent calls: updates weights in-place via load_state_dict on the
        uncompiled originals — much faster than deepcopy.  torch.compile shares
        the same underlying parameter tensors, so compiled graphs pick up the
        new weights automatically without recompilation.
        """
        if self._opponent_encoder is None:
            # First call — deepcopy, move to self._device, THEN compile.
            # .to(device) before compile ensures CUDA graphs target the correct GPU.
            enc = copy.deepcopy(agent.encoder).to(self._device)
            rssm = copy.deepcopy(agent.rssm).to(self._device)
            actor = copy.deepcopy(agent.actor).to(self._device)
            # Fix RSSM._device so initial() creates tensors on the correct GPU.
            rssm._device = self._device
            for module in (enc, rssm, actor):
                module.eval()
                for p in module.parameters():
                    p.requires_grad_(False)
            # Keep uncompiled originals for efficient in-place weight updates.
            self._opponent_encoder_orig = enc
            self._opponent_rssm_orig = rssm
            self._opponent_actor_orig = actor
            if self._compile:
                self._opponent_encoder = torch.compile(enc, mode="reduce-overhead")
                self._opponent_rssm = torch.compile(rssm, mode="reduce-overhead")
                self._opponent_actor = torch.compile(actor, mode="reduce-overhead")
            else:
                self._opponent_encoder = enc
                self._opponent_rssm = rssm
                self._opponent_actor = actor
        else:
            # Subsequent calls — update parameters in-place; avoids deepcopy
            # overhead and preserves any torch.compile wrapping.
            # load_state_dict handles cross-device (train→sim) automatically.
            self._opponent_encoder_orig.load_state_dict(agent.encoder.state_dict())
            self._opponent_rssm_orig.load_state_dict(agent.rssm.state_dict())
            self._opponent_actor_orig.load_state_dict(agent.actor.state_dict())

    def _record_episode_scores(self, done):
        """Record +1 / -1 / 0 for finished episodes based on termination type.

        Reads the termination manager directly (same data source as
        ``KlaskRlAlgoObserver`` in the rl_games pipeline).

        Score mapping (mirrors ``KlaskRlAlgoObserver.process_infos``):
          - goal_scored      → +1  (player scored)
          - opponent_in_goal → +1  (opponent fell into its own goal)
          - goal_conceded    → -1  (opponent scored)
          - player_in_goal   → -1  (player fell into its own goal)
          - time_out         →  0  (draw)
        """
        term_mgr = self.env.unwrapped.termination_manager
        done_mask = done.bool()

        # Map termination term names to scores.
        score_map = {
            "goal_scored": 1.0,
            "opponent_in_goal": 1.0,
            "goal_conceded": -1.0,
            "player_in_goal": -1.0,
            "dead_ball_won": 1.0,
            "dead_ball_lost": -1.0,
            "biscuits_won": 1.0,  # env.biscuits rule (2026-11-18): the opponent's peg held >= 2 biscuits
            "biscuits_lost": -1.0,
            "time_out": 0.0,
        }

        # Accumulate per-env scores on GPU, then do a single GPU→CPU transfer.
        # This avoids up to 5 separate .item() syncs (one per term) in the original loop.
        env_scores = torch.zeros(done_mask.shape[0], dtype=torch.float32, device=done_mask.device)
        for term_name, score in score_map.items():
            if term_name not in term_mgr.active_terms:
                continue
            term_active = term_mgr.get_term(term_name)  # (num_envs,) bool
            env_scores += (term_active & done_mask).float() * score

        for s in env_scores[done_mask].tolist():
            self._score_buffer.append(s)

    def _restart_opponent_rssm(self):
        """Fresh opponent RSSM state in all envs; the next observation is treated as first."""
        num_envs = self.env.unwrapped.num_envs
        self._reset_opponent_state(num_envs)
        self._opp_is_first = torch.ones(num_envs, dtype=torch.bool, device=self._device)
        self._opp_pending_first = torch.zeros(num_envs, dtype=torch.bool, device=self._device)

    def _reset_opponent_state(self, num_envs):
        """Reset RSSM state for all environments."""
        stoch, deter = self._opponent_rssm.initial(num_envs)
        self._opp_stoch = stoch
        self._opp_deter = deter
        self._opp_prev_action = torch.zeros(
            num_envs, self._opponent_rssm._act_dim, dtype=torch.float32, device=self._device
        )

    def _override_inter_agent_action(self, like: torch.Tensor) -> torch.Tensor:
        """Build a replacement for the OTHER agent's action slot in an RSSM input."""
        if self._opponent_action_method == "zero":
            return torch.zeros_like(like)
        if self._opponent_action_method == "random":
            return 2.0 * torch.rand_like(like) - 1.0
        raise RuntimeError("called with no override active")

    @torch.no_grad()
    def _get_opponent_action(self):
        """Run the opponent's actor on the current RSSM state."""
        feat = self._opponent_rssm.get_feat(self._opp_stoch, self._opp_deter)
        action_dist = self._opponent_actor(feat)
        if self._eval_mode:
            action = action_dist.mode
        elif self._explore_rho > 0:
            from distributions import ar1_noise, normal_loc_scale, sample_with_noise

            loc, _ = normal_loc_scale(action_dist)
            prev = self._opp_noise
            if prev is None or prev.shape != loc.shape:
                prev = torch.randn_like(loc)
            reset = self._opp_noise_reset
            if reset is None or reset.shape[0] != loc.shape[0]:
                reset = torch.zeros(loc.shape[0], dtype=torch.bool, device=loc.device)
            self._opp_noise = ar1_noise(prev, self._explore_rho, reset)
            action = sample_with_noise(action_dist, self._opp_noise)
        else:
            action = action_dist.rsample()
        # Don't set _opp_prev_action here when opponent_separation is on;
        # step() will build the full 4D prev_action after both actions are known.
        if self._opponent_rssm._act_dim == action.shape[-1]:
            self._opp_prev_action = action
        return action

    @torch.no_grad()
    def _encode_opponent_obs(self, obs, is_first):
        """Advance opponent RSSM state using the latest opponent observation.

        The opponent observations are already rotated to player frame by the
        ObservationsCfg, so no additional negation is needed here.

        Parameters
        ----------
        obs : dict
            The observation dict from the environment.
        is_first : torch.Tensor
            Float tensor of shape ``(num_envs, 1)`` — ``1.0`` for envs that
            just reset, ``0.0`` otherwise.
        """

        # Build an obs dict compatible with the encoder.
        opp_obs_dict = {}
        opp_obs_dict["policy"] = obs["opponent"]
        if "opponent_image" in obs:  # absent in state-based runs
            # Preprocess (image normalisation).
            opp_obs_dict["image"] = obs["opponent_image"].float() / 255.0

        # Encode → RSSM obs step.
        embed = self._opponent_encoder(opp_obs_dict)

        self._opp_stoch, self._opp_deter, _ = self._opponent_rssm.obs_step(
            self._opp_stoch,
            self._opp_deter,
            self._opp_prev_action,
            embed,
            is_first,
        )

    def _with_terminal_opponent_obs(self, obs, info):
        """Swap terminal observations for opponent keys on done envs when available."""
        if not isinstance(info, dict):
            return obs
        terminal_obs = info.get("terminal_obs")
        terminal_env_ids = info.get("terminal_env_ids")
        if terminal_obs is None or terminal_env_ids is None:
            return obs

        env_ids = torch.as_tensor(terminal_env_ids, device=self._device, dtype=torch.long)
        if env_ids.numel() == 0:
            return obs

        out_obs = dict(obs)
        for key in ("opponent", "opponent_image"):
            if key in out_obs and key in terminal_obs:
                out_obs[key] = out_obs[key].clone()
                out_obs[key][env_ids] = terminal_obs[key].to(out_obs[key].device)
        return out_obs
