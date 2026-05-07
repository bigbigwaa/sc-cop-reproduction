from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import torch

from .algo import PPOAgent
from .train import evaluate
from .utils import get_device, load_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SC-COP checkpoint.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    cfg: Dict[str, Any] = load_yaml(args.config)
    set_seed(args.seed)
    device = get_device(args.device)
    agent = PPOAgent.from_config(cfg, device=device)
    ckpt = torch.load(Path(args.checkpoint), map_location=device)
    agent.load_state_dict(ckpt["agent"], strict=True)
    metrics = evaluate(agent, str(cfg.get("env", "toy")), dict(cfg.get("env_config", {})), args.episodes, args.seed)
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
