#!/usr/bin/env python3
"""
Step 2 - Re-convert the existing 4-bit PTQ models with the correct input scaling.

For each model:
  1. load the existing PTQ Keras model  (<name>_best_q4_cnn2snn.h5, saved before QAT)
  2. convert to Akida v1 with input_scaling=(255, 0)
     (Keras was trained on img/255, Akida receives uint8 0-255)
  3. save <name>_q4_ptq_scaled_akida.fbz in --out_dir (old .fbz files are not touched)
  4. map to the NPU (hw_only=True) and run the same 1000 validation images ON HARDWARE
  5. check that hardware predictions match the software predictions of stage D
     in Step 1 (<name>_diagnosis.json) and store an MD5 of the new .fbz

No TC66 needed. Requires the Akida board (akida devices -> PCIe/NSoC_v2/0).

Usage:
  python convert_fixed.py --name pilotnet \
      --q4_h5 <dir>/pilotnet_best_q4_cnn2snn.h5 \
      --diag_json ./diag_results/pilotnet_diagnosis.json \
      --data_dir <dataset> --out_dir ./akida_fixed
"""

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import akida  # noqa: E402
import cnn2snn  # noqa: E402
from cnn2snn import convert, set_akida_version, AkidaVersion  # noqa: E402

from diagnose_conversion import (load_validation_split, load_uint8_images,  # noqa: E402
                                 load_keras_quantized, akida_predict, metrics)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--q4_h5", required=True)
    ap.add_argument("--diag_json", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./akida_fixed")
    ap.add_argument("--num_samples", type=int, default=1000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    devs = akida.devices()
    if not devs:
        raise SystemExit("No Akida device found. Check 'akida devices' before running Step 2.")
    device = devs[0]
    print(f"Device: {device}")

    m_q = load_keras_quantized(args.q4_h5)
    with set_akida_version(AkidaVersion.v1):
        ak = convert(m_q, input_scaling=(255, 0))
    fbz = out_dir / f"{args.name}_q4_ptq_scaled_akida.fbz"
    ak.save(str(fbz))
    print(f"Saved: {fbz}")

    ak = akida.Model(str(fbz))            # reload from disk: test the file we ship
    ak.map(device, hw_only=True)
    print("Mapped to NPU (hw_only=True)")
    ak.summary()

    paths, y = load_validation_split(args.data_dir, args.num_samples)
    x_u8 = load_uint8_images(paths)
    p_hw = akida_predict(ak, x_u8)

    diag = json.load(open(args.diag_json))
    p_sw = np.asarray(diag["predictions"]["D_fbz_scaled"], dtype=np.float64)
    y_diag = np.asarray(diag["ground_truth"], dtype=np.float64)

    res = {
        "name": args.name,
        "fbz": str(fbz),
        "fbz_md5": md5(fbz),
        "source_h5": str(args.q4_h5),
        "source_h5_md5": md5(args.q4_h5),
        "input_scaling": [255, 0],
        "akida": akida.__version__,
        "cnn2snn": cnn2snn.__version__,
        "device": str(device),
        "labels_match_step1": bool(np.array_equal(y, y_diag)),
        "hw_vs_sw_max_abs_diff": float(np.max(np.abs(p_hw - p_sw))),
        "metrics_hw": metrics(y, p_hw),
        "predictions_hw": p_hw.tolist(),
    }
    m = res["metrics_hw"]
    print(f"\nHW  MSE {m['mse']:.4f}  MAE {m['mae']:.4f}  R2 {m['r2']:.3f}  r {m['pearson_r']:.3f}")
    print(f"HW vs Step-1 software (stage D): max |diff| = {res['hw_vs_sw_max_abs_diff']:.2e}")
    print(f"MD5 {res['fbz_md5']}")

    with open(out_dir / f"{args.name}_conversion_check.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
