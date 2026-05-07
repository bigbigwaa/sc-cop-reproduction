# Reproduction notes

## Implemented from the manuscript

1. SC-COP does not place collision penalty in the reward. The environment returns a separate binary cost and the Lagrange multiplier enforces the safety constraint.
2. The actor uses a Beta distribution. Network outputs are passed through Softplus, shifted by +1, and clamped to avoid singular distributions and gradient explosion.
3. Actions are sampled in `[0, 1]` and mapped to acceleration `[-5, 5] m/s^2` and steering `[-0.5, 0.5] rad`.
4. The encoder sanitizes NaN/Inf observations before the neural network and applies LayerNorm after the first hidden layer.
5. The critic has two heads: reward value and cost value.
6. Default hyperparameters mirror the manuscript: PPO clip 0.2, discount 0.99, GAE 0.95, minibatch size 64, 4 PPO epochs, actor LR 1e-4, critic LR 3e-4, initial lambda 2.0, and lambda LR 0.01.

## SUMO topology

The network generator creates:

- A three-lane mainline.
- A one-lane on-ramp.
- A four-lane merge section from x=800 m to x=1200 m. Lane 0 is the ramp/acceleration lane and is not connected downstream.
- A three-lane downstream mainline.

The mainline traffic mixture is represented by four flows:

| Vehicle type | Probability | Speed factor | Min gap | Accel | Decel | Imperfection |
|---|---:|---:|---:|---:|---:|---:|
| Aggressive | 0.20 | 1.10 | 1.5 | 3.0 | 5.0 | 0.4 |
| Conservative | 0.20 | 0.90 | 3.0 | 2.2 | 4.0 | 0.2 |
| Normal | 0.50 | 1.00 | 2.5 | 2.6 | 4.5 | 0.5 |
| Truck/Bus | 0.10 | 0.85 | 4.0 | 1.5 | 3.0 | 0.2 |

## Caveat

The toy environment is a unit-test environment, not a simulator-level reproduction. Use `configs/sumo_sc_cop.yaml` to reproduce the paper setting more closely.
