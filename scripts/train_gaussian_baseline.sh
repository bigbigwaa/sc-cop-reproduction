#!/usr/bin/env bash
set -euo pipefail
python -m sc_cop.envs.build_sumo_net --out sumo/generated
python -m sc_cop.train --config configs/gaussian_baseline.yaml
