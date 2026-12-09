#!/usr/bin/env python3
"""
Step 4 - Mac benchmark (float32 Keras) with CodeCarbon, corrected protocol.

Inference modes
  --mode direct  : tf.function(model(x, training=False)), batch 1  (corrected baseline)
  --mode predict : model.predict(x, verbose=0), batch 1           (original paper method)
Devices
  --device gpu   : default (tensorflow-metal)
  --device cpu   : GPU hidden from TensorFlow

Protocol: [idle_pre] -> warmup -> rep 1 -> [gap] -> rep 2 ... -> [gap]
Every segment (idle and repetition) has its OWN CodeCarbon tracker, so energy
and power are measured per segment and the idle reference for each repetition
comes from the adjacent gaps.

CodeCarbon is designed for session-level accounting (minutes to hours). On
Apple Silicon each measurement launches powermetrics for about 1 s per chip
part and extrapolates that power over the interval. Segments must therefore
span several measurement intervals:
  --measure_power_secs 15   CodeCarbon's default interval
  --min_rep_s 60            each repetition repeats passes over the evaluation
                            images until at least 60 s have elapsed
The first campaign (raw/mac_codecarbon_short/) used a 1 s interval and
2-32 s repetitions, which is outside that design range.

IMPORTANT: run with sudo so CodeCarbon can read Apple's powermetrics.
Without it CodeCarbon falls back to a constant TDP-based estimate; the script
records which mode was used ("cc_hardware" in the summary).

  sudo "$(which python)" benchmark_mac_codecarbon.py --mode direct --device gpu \
      --name pilotnet --model <dir>/pilotnet_float32.h5 \
      --data_dir <dataset> --out_dir ./bench_mac
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import cv2  # noqa: E402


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


def load_float_images(paths):
    out = []
    for p in paths:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)[60:-25, :]
        img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_LINEAR)
        out.append(img.astype(np.float32) / 255.0)
    return np.stack(out)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


MEASURE_SECS = 15.0


class Segment:
    """One CodeCarbon tracker per segment; returns energy components in joules."""

    def __init__(self, name, out_dir, tag):
        from codecarbon import EmissionsTracker
        self.name = name
        self.tr = EmissionsTracker(project_name=f"{tag}_{name}", measure_power_secs=MEASURE_SECS,
                                   save_to_file=True, output_dir=str(out_dir),
                                   output_file=f"{tag}_codecarbon.csv",
                                   log_level="error", tracking_mode="machine")

    def __enter__(self):
        self.tr.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.t1 = time.perf_counter()
        self.tr.stop()
        d = getattr(self.tr, "final_emissions_data", None)
        self.ok = d is not None
        if not self.ok:
            # CodeCarbon occasionally fails to close a segment (seen once on laksnet/cpu):
            # mark it and let the caller repeat the segment instead of crashing.
            print(f"  [warn] CodeCarbon returned no data for segment {self.name}; it will be repeated")
            return False
        kwh = lambda v: float(v or 0.0) * 3.6e6  # kWh -> J
        self.res = {
            "segment": self.name, "t0": self.t0, "t1": self.t1, "duration_s": self.t1 - self.t0,
            "cpu_j": kwh(d.cpu_energy), "gpu_j": kwh(d.gpu_energy), "ram_j": kwh(d.ram_energy),
            "total_j": kwh(d.energy_consumed), "cc_duration_s": float(d.duration or 0.0),
            "cpu_w_cc": float(d.cpu_power or 0), "gpu_w_cc": float(d.gpu_power or 0),
            "ram_w_cc": float(d.ram_power or 0),
            "emissions_kg": float(d.emissions or 0),
        }
        self.res["cpu_gpu_j"] = self.res["cpu_j"] + self.res["gpu_j"]
        self.meta = {"codecarbon": getattr(d, "codecarbon_version", ""),
                     "cpu_model": getattr(d, "cpu_model", ""), "gpu_model": getattr(d, "gpu_model", ""),
                     "ram_total_gb": getattr(d, "ram_total_size", ""),
                     "tracking_mode": getattr(d, "tracking_mode", ""),
                     "cc_hardware": [type(h).__name__ for h in getattr(self.tr, "_hardware", [])]}
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["direct", "predict"], required=True)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./bench_mac")
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--idle_pre", type=float, default=30.0)
    ap.add_argument("--gap", type=float, default=10.0)
    ap.add_argument("--measure_power_secs", type=float, default=15.0,
                    help="CodeCarbon measurement interval (CodeCarbon default: 15 s)")
    ap.add_argument("--min_rep_s", type=float, default=0.0,
                    help="minimum duration of each repetition; passes are repeated until reached")
    args = ap.parse_args()
    global MEASURE_SECS
    MEASURE_SECS = args.measure_power_secs

    import tensorflow as tf
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    tag = f"{args.name}_{args.mode}_{args.device}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== {tag} ===")

    paths, y = load_validation_split(args.data_dir, args.num_samples)
    X = load_float_images(paths)
    n = len(y)

    model = tf.keras.models.load_model(str(args.model), compile=False)
    if args.mode == "direct":
        fn = tf.function(lambda x: model(x, training=False),
                         input_signature=[tf.TensorSpec([1, 66, 200, 3], tf.float32)])
        infer = lambda x: float(fn(x[None]).numpy().ravel()[0])
    else:
        infer = lambda x: float(model.predict(x[None], verbose=0).ravel()[0])

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": sh("sysctl -n machdep.cpu.brand_string"),
        "hw_model": sh("sysctl -n hw.model"), "mem_bytes": sh("sysctl -n hw.memsize"),
        "power_source": sh("pmset -g batt | head -1"),
        "tensorflow": tf.__version__,
        "visible_devices": [d.name for d in tf.config.get_visible_devices()],
        "running_as_root": (os.geteuid() == 0) if hasattr(os, "geteuid") else None,
        "mode": args.mode, "device": args.device,
    }
    print(json.dumps(env, indent=1))

    def run_segment(name, body, tries=3):
        for t in range(tries):
            with Segment(name, out_dir, tag) as s:
                out = body()
            if s.ok:
                return s, out
        raise SystemExit(f"CodeCarbon failed {tries} times on segment {name}")

    segs = []
    s, _ = run_segment("idle_pre", lambda: time.sleep(args.idle_pre))
    segs.append(s.res)
    cc_meta = s.meta
    print(f"CodeCarbon hardware: {cc_meta['cc_hardware']}  (AppleSiliconChip = powermetrics)")

    for i in range(args.warmup):
        infer(X[i % n])

    reps, preds_first = [], None
    for r in range(args.reps):
        s, _ = run_segment(f"gap_{r}", lambda: time.sleep(args.gap))
        segs.append(s.res)

        def body():
            lat = []
            preds = np.empty(n)
            t_start = time.perf_counter()
            ps = 0
            while ps < args.passes or (time.perf_counter() - t_start) < args.min_rep_s:
                for i in range(n):
                    a = time.perf_counter()
                    p = infer(X[i])
                    lat.append(time.perf_counter() - a)
                    if ps == 0:
                        preds[i] = p
                ps += 1
            return np.array(lat), preds, len(lat)
        s, (lat, preds, k) = run_segment(f"rep_{r}", body)
        segs.append(s.res)
        if preds_first is None:
            preds_first = preds.copy()
        reps.append({"rep": r, **s.res, "n_inferences": k, "n_passes": k // n,
                     "lat_ms_mean": float(lat.mean() * 1e3), "lat_ms_std": float(lat.std() * 1e3),
                     "lat_ms_p50": float(np.percentile(lat, 50) * 1e3),
                     "lat_ms_p95": float(np.percentile(lat, 95) * 1e3),
                     "preds_max_abs_diff_vs_rep0": float(np.max(np.abs(preds - preds_first)))})
        print(f"  rep {r}: {s.res['duration_s']:.2f} s, {lat.mean() * 1e3:.3f} ms/inf, "
              f"CPU+GPU {s.res['cpu_gpu_j']:.2f} J")

    s, _ = run_segment(f"gap_{args.reps}", lambda: time.sleep(args.gap))
    segs.append(s.res)

    seg = {x["segment"]: x for x in segs}
    for rp in reps:
        r = rp["rep"]
        for comp in ["cpu_gpu_j", "total_j"]:
            idle_w = np.mean([seg[f"gap_{r}"][comp] / seg[f"gap_{r}"]["duration_s"],
                              seg[f"gap_{r + 1}"][comp] / seg[f"gap_{r + 1}"]["duration_s"]])
            key = comp.replace("_j", "")
            rp[f"idle_{key}_w"] = float(idle_w)
            rp[f"power_{key}_w"] = rp[comp] / rp["duration_s"]
            rp[f"gross_{key}_mwh_per_1000"] = rp[comp] / 3.6 / rp["n_inferences"] * 1000
            rp[f"net_{key}_mwh_per_1000"] = (rp[comp] - idle_w * rp["duration_s"]) / 3.6 / rp["n_inferences"] * 1000

    e = preds_first - y

    def agg(key):
        v = np.array([rp[key] for rp in reps], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max())}

    keys = ["lat_ms_mean", "power_cpu_gpu_w", "idle_cpu_gpu_w", "gross_cpu_gpu_mwh_per_1000",
            "net_cpu_gpu_mwh_per_1000", "power_total_w", "idle_total_w",
            "gross_total_mwh_per_1000", "net_total_mwh_per_1000", "duration_s"]
    summary = {
        "tag": tag, "settings": vars(args), "env": env, "codecarbon": cc_meta,
        "error": {"mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                  "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                  "pearson_r": float(np.corrcoef(y, preds_first)[0, 1])},
        "aggregate": {k: agg(k) for k in keys},
        "repetitions": reps, "segments": segs,
        "ground_truth": y.tolist(), "predictions": preds_first.tolist(),
    }
    with open(out_dir / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    a = summary["aggregate"]
    print(f"\nError: MSE {summary['error']['mse']:.4f}  R2 {summary['error']['r2']:.3f}")
    print(f"Latency       {a['lat_ms_mean']['mean']:.3f} ± {a['lat_ms_mean']['std']:.3f} ms")
    print(f"CPU+GPU power {a['power_cpu_gpu_w']['mean']:.3f} W (idle {a['idle_cpu_gpu_w']['mean']:.3f} W)")
    print(f"Gross CPU+GPU {a['gross_cpu_gpu_mwh_per_1000']['mean']:.3f} mWh / 1000 inf")
    print(f"Net   CPU+GPU {a['net_cpu_gpu_mwh_per_1000']['mean']:.3f} mWh / 1000 inf")
    print(f"Gross total   {a['gross_total_mwh_per_1000']['mean']:.3f} mWh / 1000 inf (incl. RAM estimate)")
    print(f"Saved: {out_dir / (tag + '_summary.json')}")


if __name__ == "__main__":
    main()
