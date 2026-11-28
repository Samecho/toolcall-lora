#!/usr/bin/env bash
set -euo pipefail
python -m pytest -q
python experiment.py "$@"
python plot.py out/results.json out/tool-calls.png
