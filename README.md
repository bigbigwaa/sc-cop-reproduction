# SC-COP Reproduction Project

This repository reproduces the method in the uploaded manuscript: **SC-COP: Safety-Critical Constraint Optimization Policy with Beta Distribution for Mixed Traffic Ramp Merging**.

It includes:

- Lagrangian PPO for safety-constrained optimization.
- Bounded Beta policy with alpha/beta clamping in `[1.001, 50.0]`.
- Sanitation-aware MLP encoder with `torch.nan_to_num` and `LayerNorm`.
- Dual reward/cost critics.
- SUMO ramp-merging environment with a 3-lane mainline, 1-lane ramp, 400 m merge zone, and heterogeneous IDM/LC2013 traffic.
- A Python-only toy environment for smoke testing when SUMO is not installed.
- A clipped Gaussian PPO baseline.

## Quick smoke test without SUMO

```bash
cd sc-cop-reproduction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m sc_cop.train --config configs/default.yaml --total-steps 4096 --rollout-steps 512 --log-dir runs/smoke
python -m sc_cop.plot --run-dir runs/smoke
```

## Full SUMO reproduction

Install SUMO 1.23.x or a compatible recent SUMO release. With conda:

```bash
conda create -n sc-cop python=3.10 -y
conda activate sc-cop
conda install -c conda-forge sumo -y
pip install -r requirements.txt
```

Build the SUMO network and route files:

```bash
python -m sc_cop.envs.build_sumo_net --out sumo/generated
```

Train SC-COP:

```bash
python -m sc_cop.train --config configs/sumo_sc_cop.yaml
```

Train the Gaussian clipped-action baseline:

```bash
python -m sc_cop.train --config configs/gaussian_baseline.yaml
```

Evaluate a checkpoint:

```bash
python -m sc_cop.eval --config configs/sumo_sc_cop.yaml --checkpoint runs/sumo_sc_cop/checkpoints/latest.pt --episodes 50
```

Plot curves:

```bash
python -m sc_cop.plot --run-dir runs/sumo_sc_cop
```

## Paper-to-code mapping

| Paper component | Code location |
|---|---|
| Observation vector `R^14` | `sc_cop/envs/*_ramp_merge_env.py` |
| Reward without collision penalty | Environment reward functions |
| Binary safety cost | Environment `info["cost"]` |
| Sanitation layer | `RobustEncoder.forward` in `sc_cop/models.py` |
| MLP + LayerNorm encoder | `RobustEncoder` in `sc_cop/models.py` |
| Beta policy clamp | `BetaActorCritic._distribution` in `sc_cop/models.py` |
| Action mapping | `BetaActorCritic.map_to_action` in `sc_cop/models.py` |
| Reward/cost critics | `BetaActorCritic` and `GaussianActorCritic` |
| Lagrangian update | `PPOAgent._update_lagrange_multiplier` in `sc_cop/algo.py` |
| PPO clip update | `PPOAgent.update` in `sc_cop/algo.py` |
| SUMO topology and traffic | `sc_cop/envs/build_sumo_net.py` |

## Outputs

Each run directory contains:

- `episode_log.csv`: episode return, cost, length, success, collision, timeout.
- `update_log.csv`: PPO losses, KL, clip fraction, entropy, lambda.
- `eval_log.csv`: evaluation metrics.
- `checkpoints/latest.pt` and `checkpoints/best.pt`.
- `figures/training_curves.png` after running `plot.py`.

## Reproduction caveat

The toy environment verifies code execution only. The paper's reported numbers require a full SUMO run with comparable simulator version, random seed policy, traffic demand, training length, and compute budget.
