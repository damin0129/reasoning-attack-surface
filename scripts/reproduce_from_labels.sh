#!/usr/bin/env bash
# Reproduce every table and figure in the paper from the released labels (no GPU / API keys needed).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 src/04_compute_metrics.py
python3 src/05_make_tables.py
python3 src/06_make_figures.py
python3 tests/verify_paper_numbers.py
