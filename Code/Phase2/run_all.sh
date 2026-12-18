#!/usr/bin/env bash
# From repo Code/ directory: bash Phase2/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
python -m Phase2.train --model vision --epochs 100 --device cpu
python -m Phase2.train --model imu --epochs 100 --device cpu
python -m Phase2.train --model fusion --epochs 100 --device cpu
python -m Phase2.evaluate --device cpu
