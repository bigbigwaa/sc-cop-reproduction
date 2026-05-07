from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .buffer import RolloutBuffer
from .models import BetaActorCritic, GaussianActorCritic
from .utils import explained_variance


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    update_epochs: int = 4
    minibatch_size: int = 64
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    cost_value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.03
    normalize_advantages: bool = True
    normalize_cost_advantages: bool = True


@dataclass
class OptimConfig:
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999


@dataclass
class LagrangianConfig:
    enabled: bool = True
    init_lambda: float = 2.0
    lr: float = 0.01
    safety_cost_limit: float = 0.2
    max_lambda: float = 20.0


class PPOAgent:
    """PPO trainer for SC-COP and Gaussian PPO."""

    def __init__(self, model: nn.Module, ppo: PPOConfig, optim: OptimConfig, lagrangian: LagrangianConfig, device: torch.device):
        self.model = model.to(device)
        self.ppo = ppo
        self.optim_cfg = optim
        self.lagrangian_cfg = lagrangian
        self.device = device
        self.lagrange_multiplier = float(lagrangian.init_lambda if lagrangian.enabled else 0.0)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.model.actor_parameters(), "lr": optim.actor_lr},
                {"params": self.model.critic_parameters(), "lr": optim.critic_lr},
            ],
            betas=(optim.beta1, optim.beta2),
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], device: torch.device) -> "PPOAgent":
        model_cfg = dict(cfg.get("model", {}))
        env_cfg = dict(cfg.get("env_config", {}))
        action_low = tuple(env_cfg.get("action_low", [-5.0, -0.5]))
        action_high = tuple(env_cfg.get("action_high", [5.0, 0.5]))
        algorithm = str(cfg.get("algorithm", "sc_cop"))
        if algorithm == "sc_cop":
            model = BetaActorCritic(
                obs_dim=int(model_cfg.get("obs_dim", 14)),
                action_dim=int(model_cfg.get("action_dim", 2)),
                hidden_dim=int(model_cfg.get("hidden_dim", 128)),
                action_low=action_low,  # type: ignore[arg-type]
                action_high=action_high,  # type: ignore[arg-type]
                alpha_min=float(model_cfg.get("alpha_min", 1.001)),
                alpha_max=float(model_cfg.get("alpha_max", 50.0)),
                beta_min=float(model_cfg.get("beta_min", 1.001)),
                beta_max=float(model_cfg.get("beta_max", 50.0)),
            )
        elif algorithm == "gaussian_ppo":
            model = GaussianActorCritic(
                obs_dim=int(model_cfg.get("obs_dim", 14)),
                action_dim=int(model_cfg.get("action_dim", 2)),
                hidden_dim=int(model_cfg.get("hidden_dim", 128)),
                action_low=action_low,  # type: ignore[arg-type]
                action_high=action_high,  # type: ignore[arg-type]
                gaussian_log_std_init=float(model_cfg.get("gaussian_log_std_init", -0.5)),
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        ppo = PPOConfig(**dict(cfg.get("ppo", {})))
        optim = OptimConfig(**dict(cfg.get("optimizer", {})))
        lagrangian = LagrangianConfig(**dict(cfg.get("lagrangian", {})))
        return cls(model=model, ppo=ppo, optim=optim, lagrangian=lagrangian, device=device)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> Dict[str, Any]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self.model.act(obs, deterministic=deterministic)
        return {
            "action": out["action"].squeeze(0).detach().cpu().numpy(),
            "raw_action": out["raw_action"].squeeze(0).detach().cpu().numpy(),
            "log_prob": float(out["log_prob"].squeeze(0).detach().cpu().item()),
            "reward_value": float(out["reward_value"].squeeze(0).detach().cpu().item()),
            "cost_value": float(out["cost_value"].squeeze(0).detach().cpu().item()),
        }

    @torch.no_grad()
    def values(self, obs_np: np.ndarray) -> tuple[float, float]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        reward_value, cost_value = self.model.values(obs)
        return float(reward_value.item()), float(cost_value.item())

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean()) / (x.std(unbiased=False) + 1e-8)

    def _update_lagrange_multiplier(self, mean_episode_cost: Optional[float]) -> None:
        if not self.lagrangian_cfg.enabled or mean_episode_cost is None:
            return
        new_value = self.lagrange_multiplier + self.lagrangian_cfg.lr * (float(mean_episode_cost) - self.lagrangian_cfg.safety_cost_limit)
        self.lagrange_multiplier = float(np.clip(new_value, 0.0, self.lagrangian_cfg.max_lambda))

    def update(self, buffer: RolloutBuffer, last_reward_value: float, last_cost_value: float, mean_episode_cost: Optional[float]) -> Dict[str, float]:
        data = buffer.compute(last_reward_value, last_cost_value, self.ppo.gamma, self.ppo.gae_lambda)
        self._update_lagrange_multiplier(mean_episode_cost)
        if self.ppo.normalize_advantages:
            data["reward_advantages"] = self._normalize(data["reward_advantages"])
        if self.ppo.normalize_cost_advantages:
            data["cost_advantages"] = self._normalize(data["cost_advantages"])

        metrics: Dict[str, float] = {}
        n_updates = 0
        stop_early = False
        for _epoch in range(self.ppo.update_epochs):
            for batch in RolloutBuffer.minibatches(data, self.ppo.minibatch_size, shuffle=True):
                eval_out = self.model.evaluate_actions(batch.obs, batch.raw_actions)
                new_log_probs = eval_out["log_prob"]
                entropy = eval_out["entropy"]
                new_reward_values = eval_out["reward_value"]
                new_cost_values = eval_out["cost_value"]

                combined_adv = batch.reward_advantages
                if self.lagrangian_cfg.enabled:
                    combined_adv = (batch.reward_advantages - self.lagrange_multiplier * batch.cost_advantages) / (1.0 + self.lagrange_multiplier)

                log_ratio = new_log_probs - batch.old_log_probs
                ratio = torch.exp(log_ratio)
                pg_loss_1 = ratio * combined_adv
                pg_loss_2 = torch.clamp(ratio, 1.0 - self.ppo.clip_coef, 1.0 + self.ppo.clip_coef) * combined_adv
                policy_loss = -torch.min(pg_loss_1, pg_loss_2).mean()
                reward_value_loss = F.mse_loss(new_reward_values, batch.reward_returns)
                cost_value_loss = F.mse_loss(new_cost_values, batch.cost_returns)
                entropy_mean = entropy.mean()
                loss = policy_loss + self.ppo.value_coef * reward_value_loss + self.ppo.cost_value_coef * cost_value_loss - self.ppo.entropy_coef * entropy_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.ppo.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.ppo.clip_coef).float().mean().item()
                metrics = {
                    "loss": float(loss.item()),
                    "policy_loss": float(policy_loss.item()),
                    "reward_value_loss": float(reward_value_loss.item()),
                    "cost_value_loss": float(cost_value_loss.item()),
                    "entropy": float(entropy_mean.item()),
                    "approx_kl": float(approx_kl),
                    "clip_frac": float(clip_frac),
                    "lagrange_multiplier": float(self.lagrange_multiplier),
                }
                n_updates += 1
                if self.ppo.target_kl is not None and approx_kl > 1.5 * self.ppo.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        with torch.no_grad():
            reward_values, cost_values = self.model.values(data["obs"])
            metrics["explained_variance_reward"] = explained_variance(reward_values, data["reward_returns"])
            metrics["explained_variance_cost"] = explained_variance(cost_values, data["cost_returns"])
        metrics["num_optimizer_steps"] = float(n_updates)
        if mean_episode_cost is not None:
            metrics["mean_episode_cost_for_lambda"] = float(mean_episode_cost)
        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "lagrange_multiplier": self.lagrange_multiplier}

    def load_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=strict)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "lagrange_multiplier" in state:
            self.lagrange_multiplier = float(state["lagrange_multiplier"])
