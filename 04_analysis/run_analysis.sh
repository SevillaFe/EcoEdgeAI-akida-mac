#!/usr/bin/env bash
# Regenerates every table (results/*.csv) and figure (results/figures/*.pdf) of the paper from raw/.
set -e
cd "$(dirname "$0")/.."
python 04_analysis/compute_results.py --rpi5 raw/rpi5_tc66 --macpm raw/mac_powermetrics \
  --maccc raw/mac_codecarbon --diag raw/conversion --initial raw/mac_initial_campaign --out results
