from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import torch
from tqdm import tqdm

from .algo import PPOAgent
from .buffer import RolloutBuffer
from .envs.toy_ramp_merge_env import ToyRampMergeEnv
from .utils import append_csv_row, ensure_dir, get_device, load_yaml, save_json, set_seed, safe_mean


def make_env(env_name: str, env_config: Dict[str, Any]):
    if env_name == "toy":
        return ToyRampMergeEnv(env_config)
    if env_name == "sumo":
        from .envs.sumo_ramp_merge_env import SumoRampMergeEnv
        return SumoRampMergeEnv(env_config)
    raise ValueError(f"Unknown env: {env_name}")


def evaluate(agent: PPOAgent, env_name: str, env_config: Dict[str, Any], episodes: int, seed: int) -> Dict[str, float]:
    env = make_env(env_name, env_config)
    returns, costs, successes, collisions, timeouts, lengths = [], [], [], [], [], []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ret = 0.0
            cost_sum = 0.0
            length = 0
            info = {}
            while not done:
                out = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(out["action"])
                done = bool(terminated or truncated)
                ret += float(reward)
                cost_sum += float(info.get("cost", 0.0))
                length += 1
            returns.append(ret)
            costs.append(cost_sum)
            successes.append(float(info.get("success", False)))
            collisions.append(float(info.get("collision", False)))
            timeouts.append(float(info.get("timeout", False)))
            lengths.append(length)
    finally:
        env.close()
    return {
        "eval_return": safe_mean(returns),
        "eval_cost": safe_mean(costs),
        "eval_success_rate": safe_mean(successes),
        "eval_collision_rate": safe_mean(collisions),
        "eval_timeout_rate": safe_mean(timeouts),
        "eval_length": safe_mean(lengths),
    }


def save_checkpoint(path: Path, agent: PPOAgent, cfg: Dict[str, Any], global_step: int, best_score: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"agent": agent.state_dict(), "config": cfg, "global_step": global_step, "best_score": best_score}, path)


def train(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(str(cfg.get("device", "auto")))
    log_dir = ensure_dir(cfg.get("log_dir", "runs/sc_cop"))
    ensure_dir(log_dir / "checkpoints")
    save_json(log_dir / "config_resolved.json", cfg)

    env_name = str(cfg.get("env", "toy"))
    env_config = dict(cfg.get("env_config", {}))
    env = make_env(env_name, env_config)
    agent = PPOAgent.from_config(cfg, device=device)
    obs_dim = int(cfg.get("model", {}).get("obs_dim", 14))
    action_dim = int(cfg.get("model", {}).get("action_dim", 2))
    rollout_steps = int(cfg.get("rollout_steps", 2048))
    total_steps = int(cfg.get("total_steps", 200000))
    eval_interval = int(cfg.get("eval_interval", 10000))
    save_interval = int(cfg.get("save_interval", 50000))
    num_eval_episodes = int(cfg.get("num_eval_episodes", 20))

    buffer = RolloutBuffer(obs_dim, action_dim, rollout_steps, device)
    obs, _ = env.reset(seed=seed)
    global_step = 0
    episode_idx = 0
    episode_return = 0.0
    episode_cost = 0.0
    episode_len = 0
    completed_costs = []
    best_score = -float("inf")
    next_eval = eval_interval
    next_save = save_interval
    start_time = time.time()

    pbar = tqdm(total=total_steps, desc="training", dynamic_ncols=True)
    try:
        while global_step < total_steps:
            buffer.reset()
            rollout_episode_costs = []
            last_done = False
            for _ in range(rollout_steps):
                out = agent.act(obs, deterministic=False)
                next_obs, reward, terminated, truncated, info = env.step(out["action"])
                done = bool(terminated or truncated)
                cost = float(info.get("cost", 0.0))
                buffer.add(obs, out["raw_action"], out["log_prob"], reward, cost, done, out["reward_value"], out["cost_value"])
                obs = next_obs
                global_step += 1
                pbar.update(1)
                episode_return += float(reward)
                episode_cost += cost
                episode_len += 1
                last_done = done

                if done:
                    episode_idx += 1
                    rollout_episode_costs.append(episode_cost)
                    completed_costs.append(episode_cost)
                    append_csv_row(log_dir / "episode_log.csv", {
                        "global_step": global_step,
                        "episode": episode_idx,
                        "return": episode_return,
                        "cost": episode_cost,
                        "length": episode_len,
                        "success": int(bool(info.get("success", False))),
                        "collision": int(bool(info.get("collision", False))),
                        "timeout": int(bool(info.get("timeout", False))),
                        "lagrange_multiplier": agent.lagrange_multiplier,
                        "elapsed_sec": time.time() - start_time,
                    })
                    obs, _ = env.reset(seed=seed + episode_idx)
                    episode_return = 0.0
                    episode_cost = 0.0
                    episode_len = 0
                    last_done = False

                if global_step >= total_steps:
                    break

            if last_done:
                last_reward_value, last_cost_value = 0.0, 0.0
            else:
                last_reward_value, last_cost_value = agent.values(obs)
            mean_episode_cost = safe_mean(rollout_episode_costs, default=None) if rollout_episode_costs else None
            update_metrics = agent.update(buffer, last_reward_value, last_cost_value, mean_episode_cost)
            append_csv_row(log_dir / "update_log.csv", {
                "global_step": global_step,
                "episodes": episode_idx,
                "mean_recent_episode_cost": safe_mean(completed_costs[-50:]) if completed_costs else 0.0,
                "elapsed_sec": time.time() - start_time,
                **update_metrics,
            })

            if global_step >= next_eval:
                eval_metrics = evaluate(agent, env_name, env_config, num_eval_episodes, seed + 100000 + global_step)
                append_csv_row(log_dir / "eval_log.csv", {"global_step": global_step, "episodes": episode_idx, **eval_metrics})
                score = eval_metrics["eval_success_rate"] - 2.0 * eval_metrics["eval_collision_rate"] - 0.1 * eval_metrics["eval_cost"]
                if score > best_score:
                    best_score = score
                    save_checkpoint(log_dir / "checkpoints" / "best.pt", agent, cfg, global_step, best_score)
                next_eval += eval_interval

            if global_step >= next_save:
                save_checkpoint(log_dir / "checkpoints" / "latest.pt", agent, cfg, global_step, best_score)
                next_save += save_interval

        save_checkpoint(log_dir / "checkpoints" / "latest.pt", agent, cfg, global_step, best_score)
    finally:
        pbar.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SC-COP or Gaussian PPO baseline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--env", type=str, choices=["toy", "sumo"], default=None)
    parser.add_argument("--algorithm", type=str, choices=["sc_cop", "gaussian_ppo"], default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    if args.env is not None:
        cfg["env"] = args.env
    if args.algorithm is not None:
        cfg["algorithm"] = args.algorithm
    if args.total_steps is not None:
        cfg["total_steps"] = args.total_steps
    if args.rollout_steps is not None:
        cfg["rollout_steps"] = args.rollout_steps
    if args.log_dir is not None:
        cfg["log_dir"] = args.log_dir
    if args.device is not None:
        cfg["device"] = args.device
    train(cfg)


if __name__ == "__main__":
    main()
