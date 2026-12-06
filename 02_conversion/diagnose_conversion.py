#!/usr/bin/env python3
"""
Step 1 - Diagnose where the steering error appears in the Akida pipeline.

Runs the SAME 1000 validation images used by unified_benchmark_*.py through
every stage of the conversion chain and stores predictions and metrics:

  A   float32 Keras model            input float [0,1]
  B   cnn2snn 4-bit Keras (PTQ .h5)  input float [0,1]
  B2  cnn2snn 4-bit Keras (QAT .h5)  input float [0,1]      (if --qat_h5 given)
  C   existing .fbz (benchmarked)    input uint8 [0,255]
  D   B re-converted with input_scaling=(255, 0)   input uint8 [0,255]

Expected if the input-scaling hypothesis is right:
  A ~ B  (quantization alone costs little),  C >> B,  D ~ B.

Nothing is written next to the models. No TC66 is needed.
Akida stages run on the NPU if --use_hw is given, otherwise in software
(results are bit-identical; software is just slower).

Usage (one model):
  python diagnose_conversion.py \
      --name pilotnet \
      --fp32_h5   <dir>/pilotnet_float32_best.h5 \
      --q4_h5     <dir>/pilotnet_best_q4_cnn2snn.h5 \
      --fbz       <dir>/pilotnet_best_q4_akida.fbz \
      --data_dir  <dataset dir with driving_log.csv and IMG/> \
      --out_dir   ./diag_results \
      [--qat_h5   <dir>/pilotnet_best_q4_qat_cnn2snn.h5] \
      [--bench_json <dir>/pilotnet_best_q4_unified_benchmark_results.json] \
      [--use_hw]
"""

import argparse
import inspect
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
import tensorflow as tf  # noqa: E402
import akida  # noqa: E402
import cnn2snn  # noqa: E402
from cnn2snn import convert, set_akida_version, AkidaVersion  # noqa: E402


# --------------------------------------------------------------------------
# Data: identical selection and preprocessing to unified_benchmark_*.py
# --------------------------------------------------------------------------

def load_validation_split(data_dir, num_samples=1000):
    columns = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]
    df = pd.read_csv(Path(data_dir) / "driving_log.csv", names=columns)
    df_val = df.iloc[int(0.8 * len(df)):].reset_index(drop=True)
    paths, y = [], []
    for _, row in df_val.iterrows():
        if len(paths) >= num_samples:
            break
        p = os.path.join(data_dir, "IMG", os.path.basename(str(row["center"]).strip()))
        if os.path.exists(p):
            paths.append(p)
            y.append(float(row["steering"]))
    return paths, np.array(y, dtype=np.float32)


def load_uint8_images(paths):
    imgs = []
    for p in paths:
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img[60:-25, :]
        img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_LINEAR)
        imgs.append(img.astype(np.uint8))
    return np.stack(imgs)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_keras_float(path):
    return tf.keras.models.load_model(str(path), compile=False)


def load_keras_quantized(path):
    return cnn2snn.load_quantized_model(str(path), compile=False) \
        if "compile" in inspect.signature(cnn2snn.load_quantized_model).parameters \
        else cnn2snn.load_quantized_model(str(path))


def keras_predict(model, x_float, batch=100):
    out = []
    for i in range(0, len(x_float), batch):
        out.append(np.asarray(model(x_float[i:i + batch], training=False)).reshape(-1))
    return np.concatenate(out)


def akida_predict(ak_model, x_uint8, batch=100):
    out = []
    for i in range(0, len(x_uint8), batch):
        out.append(np.asarray(ak_model.predict(x_uint8[i:i + batch]), dtype=np.float64).reshape(-1))
    return np.concatenate(out)


def maybe_map(ak_model, device):
    if device is None:
        return "software"
    try:
        ak_model.map(device, hw_only=True)
        return "hardware"
    except Exception as e:  # fall back silently but record it
        print(f"   ! mapping failed ({e}); running in software")
        return "software"


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(y, p):
    err = p - y
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan")
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(err))),
        "r2": 1.0 - float(np.sum(err ** 2)) / ss_tot,
        "pearson_r": r,
        "bias": float(err.mean()),
        "pred_std": float(np.std(p)),
        "pred_min": float(p.min()),
        "pred_max": float(p.max()),
        "n_unique_pred": int(len(np.unique(np.round(p, 6)))),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fp32_h5", required=True)
    ap.add_argument("--q4_h5", required=True)
    ap.add_argument("--fbz", default=None, help="optional: an existing .fbz to diagnose (stage C)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./diag_results")
    ap.add_argument("--qat_h5", default=None)
    ap.add_argument("--bench_json", default=None)
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--use_hw", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "akida": akida.__version__,
        "cnn2snn": cnn2snn.__version__,
        "convert_signature": str(inspect.signature(convert)),
        "devices": [str(d) for d in akida.devices()],
    }
    print(json.dumps(env, indent=2))

    device = None
    if args.use_hw:
        devs = akida.devices()
        device = devs[0] if devs else None
        if device is None:
            print("! --use_hw given but no Akida device found; using software")

    print("\nLoading validation images ...")
    paths, y = load_validation_split(args.data_dir, args.num_samples)
    x_u8 = load_uint8_images(paths)
    x_f = x_u8.astype(np.float32) / 255.0
    print(f"   {len(y)} images, steering range [{y.min():.3f}, {y.max():.3f}]")

    preds, info = {}, {}

    # A: float32
    print("\n[A] float32 Keras, input [0,1]")
    m_fp = load_keras_float(args.fp32_h5)
    preds["A_fp32"] = keras_predict(m_fp, x_f)

    # B: PTQ quantized Keras
    print("[B] 4-bit cnn2snn Keras (PTQ .h5), input [0,1]")
    m_q = load_keras_quantized(args.q4_h5)
    preds["B_q4_keras"] = keras_predict(m_q, x_f)
    first = m_q.layers[0]
    info["first_layer"] = f"{first.__class__.__name__} {first.name}"
    info["has_rescaling_layer"] = any(
        isinstance(l, tf.keras.layers.Rescaling) for l in m_q.layers)

    # B2: QAT quantized Keras
    if args.qat_h5 and Path(args.qat_h5).exists():
        print("[B2] 4-bit cnn2snn Keras (QAT .h5), input [0,1]")
        m_qat = load_keras_quantized(args.qat_h5)
        preds["B2_q4qat_keras"] = keras_predict(m_qat, x_f)
        # Same weights as B?  (tests whether QAT changed anything)
        wb = np.concatenate([w.ravel() for w in m_q.get_weights()])
        wq = np.concatenate([w.ravel() for w in m_qat.get_weights()])
        info["qat_vs_ptq_max_abs_weight_diff"] = float(np.max(np.abs(wb - wq))) \
            if wb.shape == wq.shape else "shape mismatch"

    # C: existing fbz
    print("[C] existing .fbz, input uint8 [0,255]")
    if args.fbz and Path(args.fbz).exists():
        ak_c = akida.Model(str(args.fbz))
        info["C_backend"] = maybe_map(ak_c, device)
        t0 = time.perf_counter()
        preds["C_fbz_existing"] = akida_predict(ak_c, x_u8)
        info["C_seconds"] = time.perf_counter() - t0

    if args.bench_json and Path(args.bench_json).exists():
        bj = json.load(open(args.bench_json))
        bp = np.asarray(bj["predictions"], dtype=np.float64)
        bg = np.asarray(bj["ground_truth"], dtype=np.float64)
        info["C_vs_benchmark_max_abs_pred_diff"] = float(np.max(np.abs(bp - preds["C_fbz_existing"])))
        info["C_vs_benchmark_max_abs_label_diff"] = float(np.max(np.abs(bg - y)))

    # D: re-convert PTQ model with the correct input scaling
    print("[D] PTQ .h5 re-converted with input_scaling=(255, 0), input uint8")
    try:
        with set_akida_version(AkidaVersion.v1):
            ak_d = convert(m_q, input_scaling=(255, 0))
        info["D_backend"] = maybe_map(ak_d, device) if device is not None else "software"
        preds["D_fbz_scaled"] = akida_predict(ak_d, x_u8)
        # Also convert WITHOUT scaling in this same session: must reproduce C
        with set_akida_version(AkidaVersion.v1):
            ak_c2 = convert(m_q)
        preds["C2_fbz_reconverted_noscale"] = akida_predict(ak_c2, x_u8)
    except Exception as e:
        info["D_error"] = repr(e)
        print(f"   ! re-conversion failed: {e}")

    # Summary
    summary = {k: metrics(y, v) for k, v in preds.items()}
    summary["baseline_zero"] = metrics(y, np.zeros_like(y) + 1e-12)
    # pairwise agreement between stages
    agree = {}
    keys = list(preds)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            agree[f"{a}__vs__{b}"] = {
                "max_abs_diff": float(np.max(np.abs(preds[a] - preds[b]))),
                "pearson_r": float(np.corrcoef(preds[a], preds[b])[0, 1])
                if np.std(preds[a]) > 0 and np.std(preds[b]) > 0 else float("nan"),
            }

    print(f"\n{'stage':<28}{'MSE':>9}{'MAE':>9}{'R2':>9}{'r':>8}{'unique':>8}")
    for k, m in summary.items():
        print(f"{k:<28}{m['mse']:>9.4f}{m['mae']:>9.4f}{m['r2']:>9.3f}"
              f"{m['pearson_r']:>8.3f}{m['n_unique_pred']:>8d}")
    print("\ninfo:", json.dumps(info, indent=2))

    result = {
        "name": args.name,
        "env": env,
        "info": info,
        "files": {k: str(getattr(args, k)) for k in
                  ["fp32_h5", "q4_h5", "fbz", "qat_h5", "bench_json"]},
        "summary": summary,
        "agreement": agree,
        "ground_truth": y.tolist(),
        "image_files": [os.path.basename(p) for p in paths],
        "predictions": {k: v.tolist() for k, v in preds.items()},
    }
    out = out_dir / f"{args.name}_diagnosis.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
