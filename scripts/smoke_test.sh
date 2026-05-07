#!/usr/bin/env bash
set -euo pipefail
python -m sc_cop.train --config configs/default.yaml --total-steps 4096 --rollout-steps 512 --log-dir runs/smoke
python -m sc_cop.plot --run-dir runs/smoke
