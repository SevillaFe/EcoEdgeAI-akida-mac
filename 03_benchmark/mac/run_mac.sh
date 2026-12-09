#!/usr/bin/env bash
# Run on the Mac (mains power, other apps closed, do not touch). Activate the TensorFlow env first.
# powermetrics needs root: you will be asked for your password once.
#   bash run_mac.sh            -> powermetrics runs (direct + predict, CPU + GPU)  ~70 min
#   bash run_mac.sh codecarbon -> CodeCarbon comparison runs (12 configurations)   ~2 h
#   bash run_mac.sh codecarbon laksnet_direct_cpu -> one configuration only        ~9 min
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/udacity}"
MODELS="$ROOT/models"
PY="$(which python)"; sudo -v
if [ "${1:-}" = "codecarbon" ]; then
  # CodeCarbon protocol: default 15 s interval, repetitions of at least 60 s, 30 s gaps (~9 min per run)
  OUT="$ROOT/raw/mac_codecarbon"; mkdir -p "$OUT"
  ONLY="${2:-}"   # optional: run a single tag, e.g. laksnet_direct_cpu
  for m in pilotnet laksnet mininet; do
    for mode in direct predict; do
      for dev in cpu gpu; do
        tag="${m}_${mode}_${dev}"
        [ -n "$ONLY" ] && [ "$ONLY" != "$tag" ] && continue
        sudo caffeinate -di "$PY" benchmark_mac_codecarbon.py --mode $mode --device $dev --name "$m" \
          --measure_power_secs 15 --min_rep_s 60 --gap 30 --idle_pre 60 --passes 1 \
          --model "$MODELS/$m/${m}_float32.h5" --data_dir "$DATA_DIR" --out_dir "$OUT" 2>&1 | tee "$OUT/${tag}_console.txt"
      done
    done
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
