#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
python3 "$ROOT/score/score.py" \
  "$ROOT/score/sample_predictions.json" \
  "$ROOT/score/sample_ground_truth.csv" \
  --gates "$ROOT/gates/acceptance_gates.json"
