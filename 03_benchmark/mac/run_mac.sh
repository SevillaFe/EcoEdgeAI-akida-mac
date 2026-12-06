#!/usr/bin/env bash
# Run on the Mac (mains power, other apps closed, do not touch). Activate the TensorFlow env first.
# powermetrics needs root: you will be asked for your password once.
#   bash run_mac.sh            -> powermetrics runs (direct + predict, CPU + GPU)  ~70 min
#   bash run_mac.sh codecarbon -> optional CodeCarbon comparison runs              ~40 min
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/udacity}"
MODELS="$ROOT/models"
PY="$(which python)"; sudo -v
if [ "${1:-}" = "codecarbon" ]; then
  OUT="$ROOT/raw/mac_codecarbon"; mkdir -p "$OUT"
  for m in pilotnet laksnet mininet; do
    for dev in gpu cpu; do
      sudo caffeinate -di "$PY" benchmark_mac_codecarbon.py --mode direct --device $dev --name "$m" \
        --model "$MODELS/$m/${m}_float32.h5" --data_dir "$DATA_DIR" --out_dir "$OUT" 2>&1 | tee "$OUT/${m}_direct_${dev}_console.txt"
    done
    sudo caffeinate -di "$PY" benchmark_mac_codecarbon.py --mode predict --device gpu --name "$m" --passes 1 \
      --model "$MODELS/$m/${m}_float32.h5" --data_dir "$DATA_DIR" --out_dir "$OUT" 2>&1 | tee "$OUT/${m}_predict_gpu_console.txt"
  done
else
  OUT="$ROOT/raw/mac_powermetrics"; mkdir -p "$OUT"
  for m in pilotnet laksnet mininet; do
    for mode in direct predict; do
      for dev in cpu gpu; do
        sudo caffeinate -di "$PY" benchmark_mac_powermetrics.py --mode $mode --device $dev --name "$m" \
          --model "$MODELS/$m/${m}_float32.h5" --data_dir "$DATA_DIR" --out_dir "$OUT" 2>&1 | tee "$OUT/${m}_${mode}_${dev}_pm_console.txt"
      done
    done
  done
fi
sudo chown -R "$USER" "$OUT"
