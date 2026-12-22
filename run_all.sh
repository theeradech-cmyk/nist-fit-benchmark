#!/usr/bin/env bash
# Reproduce every number and figure in this repository from a clean checkout.
set -euo pipefail
python3 src/fetch_data.py data
python3 src/validate_models.py data | tee results/model_validation.txt
python3 src/run_benchmark.py data results
python3 src/make_figures.py results/results.json results
python3 src/make_report.py results/results.json RESULTS.md
echo "done: results/results.csv, results/*.png, RESULTS.md"
