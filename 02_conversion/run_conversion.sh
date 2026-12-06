#!/usr/bin/env bash
# Run on the RPi5 with the Akida board (akida devices -> PCIe/NSoC_v2/0).
# 1) PTQ  2) diagnosis (fp32 vs quantized Keras vs Akida)  3) conversion with input_scaling=(255,0) + HW check
set -e
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/udacity}"          # driving_log.csv + IMG/
MODELS="$ROOT/models"
OUT="$ROOT/raw/conversion"; mkdir -p "$OUT"
akida devices
for m in pilotnet laksnet mininet; do
  [ -f "$MODELS/$m/${m}_q4_cnn2snn.h5" ] || python quantize_ptq.py --fp32_h5 "$MODELS/$m/${m}_float32.h5" --out_h5 "$MODELS/$m/${m}_q4_cnn2snn.h5"
  # diagnosis also converts the q4 model with the correct scaling in software (stage D)
  python diagnose_conversion.py --name "$m" --fp32_h5 "$MODELS/$m/${m}_float32.h5" \
      --q4_h5 "$MODELS/$m/${m}_q4_cnn2snn.h5" \
      --data_dir "$DATA_DIR" --out_dir "$OUT" --use_hw 2>&1 | tee "$OUT/${m}_diagnosis_console.txt"
  python convert_fixed.py --name "$m" --q4_h5 "$MODELS/$m/${m}_q4_cnn2snn.h5" \
      --diag_json "$OUT/${m}_diagnosis.json" --data_dir "$DATA_DIR" --out_dir "$MODELS/$m" \
      2>&1 | tee "$OUT/${m}_conversion_console.txt"
done
