from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def rolling(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=max(1, window // 5)).mean()


def plot_run(run_dir: Path, window: int = 50) -> Path:
    episode_path = run_dir / "episode_log.csv"
    update_path = run_dir / "update_log.csv"
    if not episode_path.exists():
        raise FileNotFoundError(episode_path)
    episodes = pd.read_csv(episode_path)
    updates = pd.read_csv(update_path) if update_path.exists() else pd.DataFrame()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(episodes["global_step"], rolling(episodes["success"], window))
    ax.set_title("Success rate")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Rate")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(episodes["global_step"], rolling(episodes["collision"], window))
    ax.set_title("Collision rate")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Rate")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(episodes["global_step"], rolling(episodes["return"], window))
    ax.set_title("Mean reward")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Episode return")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(episodes["global_step"], rolling(episodes["cost"], window), label="episode cost")
    if not updates.empty and "lagrange_multiplier" in updates:
        ax2 = ax.twinx()
        ax2.plot(updates["global_step"], updates["lagrange_multiplier"], alpha=0.5, label="lambda")
        ax2.set_ylabel("Lagrange multiplier")
    ax.axhline(0.2, linestyle="--", linewidth=1.0, label="cost limit")
    ax.set_title("Safety cost")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Episode cost")
    ax.grid(True, alpha=0.3)

    out_dir = run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "training_curves.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SC-COP training curves.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    out = plot_run(args.run_dir, window=args.window)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
