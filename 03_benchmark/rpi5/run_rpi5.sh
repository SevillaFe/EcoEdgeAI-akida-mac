#!/usr/bin/env bash
# Run on the RPi5 with the Akida board AND the TC66 meter connected between supply and board.
# Close other programs; do not use the board during the run (about 40 min).
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/udacity}"
MODELS="$ROOT/models"
TC66_PORT="${TC66_PORT:-/dev/ttyACM0}"
OUT="$ROOT/raw/rpi5_tc66"; mkdir -p "$OUT"
akida devices; ls -l "$TC66_PORT"
for m in pilotnet laksnet mininet; do
  python benchmark_rpi5_tc66.py --backend akida --name "$m" --model "$MODELS/$m/${m}_q4_ptq_scaled_akida.fbz" \
      --data_dir "$DATA_DIR" --out_dir "$OUT" --tc66_port "$TC66_PORT" 2>&1 | tee "$OUT/${m}_akida_console.txt"
  python benchmark_rpi5_tc66.py --backend keras_cpu --name "$m" --model "$MODELS/$m/${m}_float32.h5" \
      --data_dir "$DATA_DIR" --out_dir "$OUT" --tc66_port "$TC66_PORT" 2>&1 | tee "$OUT/${m}_keras_cpu_console.txt"
done
