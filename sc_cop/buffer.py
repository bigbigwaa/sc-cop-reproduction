from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator

import numpy as np
import torch


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    reward_returns: torch.Tensor
    cost_returns: torch.Tensor
    reward_advantages: torch.Tensor
    cost_advantages: torch.Tensor
    old_reward_values: torch.Tensor
    old_cost_values: torch.Tensor


class RolloutBuffer:
    """Single-environment PPO buffer with reward and cost GAE."""

    def __init__(self, obs_dim: int, action_dim: int, capacity: int, device: torch.device):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.observations = []
        self.raw_actions = []
        self.log_probs = []
        self.rewards = []
        self.costs = []
        self.dones = []
        self.reward_values = []
        self.cost_values = []

    def __len__(self) -> int:
        return len(self.rewards)

    def add(self, obs, raw_action, log_prob, reward, cost, done, reward_value, cost_value) -> None:
        if len(self) >= self.capacity:
            raise RuntimeError("RolloutBuffer capacity exceeded")
        self.observations.append(np.asarray(obs, dtype=np.float32))
        self.raw_actions.append(np.asarray(raw_action, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.costs.append(float(cost))
        self.dones.append(float(done))
        self.reward_values.append(float(reward_value))
        self.cost_values.append(float(cost_value))

    def compute(self, last_reward_value: float, last_cost_value: float, gamma: float, gae_lambda: float) -> Dict[str, torch.Tensor]:
        if len(self) == 0:
            raise RuntimeError("Cannot compute an empty rollout")
        rewards = np.asarray(self.rewards, dtype=np.float32)
        costs = np.asarray(self.costs, dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)
        reward_values = np.asarray(self.reward_values + [float(last_reward_value)], dtype=np.float32)
        cost_values = np.asarray(self.cost_values + [float(last_cost_value)], dtype=np.float32)
        reward_adv = np.zeros_like(rewards, dtype=np.float32)
        cost_adv = np.zeros_like(costs, dtype=np.float32)
        last_gae_r = 0.0
        last_gae_c = 0.0
        for t in reversed(range(len(rewards))):
            next_nonterminal = 1.0 - dones[t]
            delta_r = rewards[t] + gamma * reward_values[t + 1] * next_nonterminal - reward_values[t]
            delta_c = costs[t] + gamma * cost_values[t + 1] * next_nonterminal - cost_values[t]
            last_gae_r = delta_r + gamma * gae_lambda * next_nonterminal * last_gae_r
            last_gae_c = delta_c + gamma * gae_lambda * next_nonterminal * last_gae_c
            reward_adv[t] = last_gae_r
            cost_adv[t] = last_gae_c
        reward_returns = reward_adv + reward_values[:-1]
        cost_returns = cost_adv + cost_values[:-1]
        return {
            "obs": torch.as_tensor(np.asarray(self.observations), dtype=torch.float32, device=self.device),
            "raw_actions": torch.as_tensor(np.asarray(self.raw_actions), dtype=torch.float32, device=self.device),
            "old_log_probs": torch.as_tensor(np.asarray(self.log_probs), dtype=torch.float32, device=self.device),
            "reward_returns": torch.as_tensor(reward_returns, dtype=torch.float32, device=self.device),
            "cost_returns": torch.as_tensor(cost_returns, dtype=torch.float32, device=self.device),
            "reward_advantages": torch.as_tensor(reward_adv, dtype=torch.float32, device=self.device),
            "cost_advantages": torch.as_tensor(cost_adv, dtype=torch.float32, device=self.device),
            "old_reward_values": torch.as_tensor(np.asarray(self.reward_values), dtype=torch.float32, device=self.device),
            "old_cost_values": torch.as_tensor(np.asarray(self.cost_values), dtype=torch.float32, device=self.device),
        }

    @staticmethod
    def minibatches(data: Dict[str, torch.Tensor], minibatch_size: int, shuffle: bool = True) -> Iterator[RolloutBatch]:
        n = int(data["obs"].shape[0])
        indices = np.arange(n)
        if shuffle:
            np.random.shuffle(indices)
        for start in range(0, n, minibatch_size):
            idx = torch.as_tensor(indices[start:start + minibatch_size], dtype=torch.long, device=data["obs"].device)
            yield RolloutBatch(
                obs=data["obs"][idx],
                raw_actions=data["raw_actions"][idx],
                old_log_probs=data["old_log_probs"][idx],
                reward_returns=data["reward_returns"][idx],
                cost_returns=data["cost_returns"][idx],
                reward_advantages=data["reward_advantages"][idx],
                cost_advantages=data["cost_advantages"][idx],
                old_reward_values=data["old_reward_values"][idx],
                old_cost_values=data["old_cost_values"][idx],
            )
