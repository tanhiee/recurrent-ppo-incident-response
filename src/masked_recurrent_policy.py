"""Logit-maskable Recurrent Actor-Critic Policy for RecurrentPPO.

This policy subclass overrides the standard RecurrentActorCriticPolicy in sb3-contrib
to apply logit-level masking based on the input observations, ensuring that invalid
incident-response actions have exactly zero probability.
"""

from typing import Tuple, Union, Optional, Dict
import numpy as np
import torch as th
from torch import nn
from gymnasium import spaces

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import Distribution
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates

class MaskedRecurrentActorCriticPolicy(RecurrentActorCriticPolicy):
    """Custom RecurrentActorCriticPolicy that performs logit masking based on observation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Extract topology info from space
        self.n_hosts = len(self.action_space.nvec)
        self.obs_channels = self.observation_space.shape[0] // self.n_hosts

    def forward(
        self,
        obs: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor, RNNStates]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features
        else:
            pi_features, vf_features = features
            
        latent_pi, lstm_states_pi = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
            lstm_states_vf = (lstm_states_pi[0].detach(), lstm_states_pi[1].detach())
        else:
            latent_vf = self.critic(vf_features)
            lstm_states_vf = lstm_states_pi

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi, obs)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob, RNNStates(lstm_states_pi, lstm_states_vf)

    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: Tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> Tuple[Distribution, Tuple[th.Tensor, ...]]:
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, lstm_states = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi, obs), lstm_states

    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor, lstm_states: RNNStates, episode_starts: th.Tensor
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features
        else:
            pi_features, vf_features = features
            
        latent_pi, _ = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, _ = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(vf_features)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        distribution = self._get_action_dist_from_latent(latent_pi, obs)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor, obs: Optional[th.Tensor] = None) -> Distribution:
        """Apply observation-based masking to the logits before computing distributions."""
        action_logits = self.action_net(latent_pi)
        
        if obs is None:
            # Fallback when obs is not provided
            return self.action_dist.proba_distribution(action_logits=action_logits)
            
        batch_size = obs.shape[0]
        # Reshape obs to extract alert signals and downtime fraction
        obs_reshaped = obs.view(batch_size, self.n_hosts, self.obs_channels)
        alert_signals = obs_reshaped[:, :, 0]
        downtime_frac = obs_reshaped[:, :, 2]
        
        # Build mask: shape (batch_size, n_hosts, 3)
        # By default, DoNothing (index 0) is valid. Investigate (1) and Restore (2) are valid if active.
        mask = th.ones((batch_size, self.n_hosts, 3), dtype=th.bool, device=obs.device)
        active = (alert_signals > 0.5) & (downtime_frac < 0.05)
        mask[:, :, 1] = active
        mask[:, :, 2] = active
        
        flat_mask = mask.view(batch_size, -1)
        
        # Apply logit masking: set invalid action logits to -1e9
        masked_logits = action_logits.clone()
        masked_logits[~flat_mask] = -1e9
        
        return self.action_dist.proba_distribution(action_logits=masked_logits)
