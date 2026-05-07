from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.distributions import Beta, Independent, Normal
import torch.nn.functional as F


class RobustEncoder(nn.Module):
    """Sanitation-aware MLP encoder used by SC-COP."""

    def __init__(self, obs_dim: int = 14, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.fc1.weight, gain=2**0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=2**0.5)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        z1 = F.relu(self.fc1(obs))
        z2 = self.ln1(z1)
        return F.relu(self.fc2(z2))


class BetaActorCritic(nn.Module):
    """Actor-critic with bounded Beta policy and dual critics."""

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 2,
        hidden_dim: int = 128,
        action_low: Tuple[float, float] = (-5.0, -0.5),
        action_high: Tuple[float, float] = (5.0, 0.5),
        alpha_min: float = 1.001,
        alpha_max: float = 50.0,
        beta_min: float = 1.001,
        beta_max: float = 50.0,
    ) -> None:
        super().__init__()
        if action_dim != len(action_low) or action_dim != len(action_high):
            raise ValueError("action_dim must match action_low/action_high length")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.encoder = RobustEncoder(obs_dim=obs_dim, hidden_dim=hidden_dim)
        self.alpha_head = nn.Linear(hidden_dim, action_dim)
        self.beta_head = nn.Linear(hidden_dim, action_dim)
        self.reward_value_head = nn.Linear(hidden_dim, 1)
        self.cost_value_head = nn.Linear(hidden_dim, 1)
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.register_buffer("action_low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor(action_high, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in [self.alpha_head, self.beta_head]:
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)
        for layer in [self.reward_value_head, self.cost_value_head]:
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def _distribution(self, obs: torch.Tensor) -> Independent:
        h = self._features(obs)
        alpha = torch.clamp(F.softplus(self.alpha_head(h)) + 1.0, self.alpha_min, self.alpha_max)
        beta = torch.clamp(F.softplus(self.beta_head(h)) + 1.0, self.beta_min, self.beta_max)
        return Independent(Beta(alpha, beta), 1)

    def values(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._features(obs)
        reward_value = self.reward_value_head(h).squeeze(-1)
        cost_value = self.cost_value_head(h).squeeze(-1)
        return reward_value, cost_value

    def map_to_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        return self.action_low + (self.action_high - self.action_low) * raw_action

    def deterministic_raw_action(self, obs: torch.Tensor) -> torch.Tensor:
        h = self._features(obs)
        alpha = torch.clamp(F.softplus(self.alpha_head(h)) + 1.0, self.alpha_min, self.alpha_max)
        beta = torch.clamp(F.softplus(self.beta_head(h)) + 1.0, self.beta_min, self.beta_max)
        return alpha / (alpha + beta)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Dict[str, torch.Tensor]:
        dist = self._distribution(obs)
        if deterministic:
            raw_action = self.deterministic_raw_action(obs)
        else:
            raw_action = dist.sample()
        raw_action = torch.clamp(raw_action, 1e-6, 1.0 - 1e-6)
        log_prob = dist.log_prob(raw_action)
        action = self.map_to_action(raw_action)
        reward_value, cost_value = self.values(obs)
        return {
            "action": action,
            "raw_action": raw_action,
            "log_prob": log_prob,
            "reward_value": reward_value,
            "cost_value": cost_value,
        }

    def evaluate_actions(self, obs: torch.Tensor, raw_actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw_actions = torch.clamp(raw_actions, 1e-6, 1.0 - 1e-6)
        dist = self._distribution(obs)
        log_prob = dist.log_prob(raw_actions)
        entropy = dist.entropy()
        reward_value, cost_value = self.values(obs)
        return {
            "log_prob": log_prob,
            "entropy": entropy,
            "reward_value": reward_value,
            "cost_value": cost_value,
        }

    def actor_parameters(self):
        return list(self.encoder.parameters()) + list(self.alpha_head.parameters()) + list(self.beta_head.parameters())

    def critic_parameters(self):
        return list(self.reward_value_head.parameters()) + list(self.cost_value_head.parameters())


class GaussianActorCritic(nn.Module):
    """Gaussian PPO baseline with clipped physical actions."""

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 2,
        hidden_dim: int = 128,
        action_low: Tuple[float, float] = (-5.0, -0.5),
        action_high: Tuple[float, float] = (5.0, 0.5),
        gaussian_log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.encoder = RobustEncoder(obs_dim=obs_dim, hidden_dim=hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * gaussian_log_std_init)
        self.reward_value_head = nn.Linear(hidden_dim, 1)
        self.cost_value_head = nn.Linear(hidden_dim, 1)
        self.register_buffer("action_low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor(action_high, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
        for layer in [self.reward_value_head, self.cost_value_head]:
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def _mean(self, obs: torch.Tensor) -> torch.Tensor:
        h = self._features(obs)
        center = 0.5 * (self.action_low + self.action_high)
        scale = 0.5 * (self.action_high - self.action_low)
        return center + scale * torch.tanh(self.mean_head(h))

    def _distribution(self, obs: torch.Tensor) -> Independent:
        mean = self._mean(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return Independent(Normal(mean, std), 1)

    def values(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._features(obs)
        reward_value = self.reward_value_head(h).squeeze(-1)
        cost_value = self.cost_value_head(h).squeeze(-1)
        return reward_value, cost_value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Dict[str, torch.Tensor]:
        dist = self._distribution(obs)
        if deterministic:
            raw_action = self._mean(obs)
        else:
            raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action)
        action = torch.max(torch.min(raw_action, self.action_high), self.action_low)
        reward_value, cost_value = self.values(obs)
        return {
            "action": action,
            "raw_action": raw_action,
            "log_prob": log_prob,
            "reward_value": reward_value,
            "cost_value": cost_value,
        }

    def evaluate_actions(self, obs: torch.Tensor, raw_actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        dist = self._distribution(obs)
        log_prob = dist.log_prob(raw_actions)
        entropy = dist.entropy()
        reward_value, cost_value = self.values(obs)
        return {
            "log_prob": log_prob,
            "entropy": entropy,
            "reward_value": reward_value,
            "cost_value": cost_value,
        }

    def actor_parameters(self):
        return list(self.encoder.parameters()) + list(self.mean_head.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.reward_value_head.parameters()) + list(self.cost_value_head.parameters())
