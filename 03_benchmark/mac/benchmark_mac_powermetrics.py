#!/usr/bin/env python3
"""
Step 4b - Mac benchmark (float32 Keras) measured with Apple's powermetrics.

Why: CodeCarbon samples powermetrics once per second by spawning a new process,
which inflates idle power (about 4 W reported vs 0.03-0.12 W measured directly).
Here ONE powermetrics process samples CPU/GPU/ANE power every 100 ms and the
energy of each repetition is integrated only inside its time window.

Inference, batch 1, on CPU or GPU (Metal):
  --mode direct  : tf.function(model(x, training=False))   (corrected protocol)
  --mode predict : model.predict(x, verbose=0)              (protocol of the thesis / original paper)

Timing: powermetrics reports the exact length of each sample ("xx ms elapsed");
the sample timeline is rebuilt from those lengths, anchored at process start.
Each repetition is made long (about --target_s seconds, default 20 s) so a small
anchoring offset has a negligible effect. All raw samples are saved so the
offset can be checked afterwards.

Run with sudo (powermetrics needs root):
  sudo "$(which python)" benchmark_mac_powermetrics.py --device cpu --name pilotnet \
      --model <dir>/pilotnet_float32.h5 --data_dir <dataset> --out_dir ./bench_mac_pm
"""

import argparse
import csv
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import cv2  # noqa: E402


# --------------------------------------------------------------------------
# Data (identical to the other benchmarks)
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


def load_float_images(paths):
    out = []
    for p in paths:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)[60:-25, :]
        img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_LINEAR)
        out.append(img.astype(np.float32) / 255.0)
    return np.stack(out)


# --------------------------------------------------------------------------
# powermetrics reader
# --------------------------------------------------------------------------

RE_HEAD = re.compile(r"\*\*\* Sampled system activity .*\(([\d.]+)ms elapsed\) \*\*\*")
RE_CPU = re.compile(r"^CPU Power:\s*([\d.]+)\s*mW")
RE_GPU = re.compile(r"^GPU Power:\s*([\d.]+)\s*mW")
RE_ANE = re.compile(r"^ANE Power:\s*([\d.]+)\s*mW")
RE_COMB = re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")


class PowerMetrics:
    def __init__(self, interval_ms=100, cmd=None):
        self.cmd = cmd or ["powermetrics", "-i", str(interval_ms), "--samplers", "cpu_power"]
        self.samples = []      # (elapsed_ms, cpu_mW, gpu_mW, ane_mW, combined_mW, arrival_t)
        self.raw_lines = 0

    def start(self):
        self.t_launch = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def _read(self):
        cur = {"el": None, "cpu": 0.0, "gpu": 0.0, "ane": 0.0}
        for line in self.proc.stdout:
            self.raw_lines += 1
            line = line.strip()
            m = RE_HEAD.search(line)
            if m:
                cur = {"el": float(m.group(1)), "cpu": 0.0, "gpu": 0.0, "ane": 0.0}
                continue
            for key, rx in (("cpu", RE_CPU), ("gpu", RE_GPU), ("ane", RE_ANE)):
                m = rx.match(line)
                if m:
                    cur[key] = float(m.group(1))
            m = RE_COMB.match(line)
            if m and cur["el"] is not None:
                self.samples.append((cur["el"], cur["cpu"], cur["gpu"], cur["ane"],
                                     float(m.group(1)), time.perf_counter()))

    def stop(self):
        try:
            self.proc.send_signal(signal.SIGINT)
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.th.join(timeout=3)
        S = np.array(self.samples, dtype=np.float64)
        # sample k covers [t_end[k] - el[k], t_end[k]]; anchor: first sample ends
        # one interval after launch (plus a small start-up delay we cannot see)
        el = S[:, 0] / 1000.0
        t_end = self.t_launch + np.cumsum(el)
        return S, t_end - el, t_end


def window_energy(t0s, t1s, P_w, a, b):
    """Energy (J) inside [a, b] from piecewise-constant samples [t0, t1) with power P."""
    ov = np.clip(np.minimum(t1s, b) - np.maximum(t0s, a), 0, None)
    return float(np.sum(ov * P_w)), float(np.sum(ov))


def mean_power(t0s, t1s, P_w, a, b, trim=1.0):
    E, d = window_energy(t0s, t1s, P_w, a + trim, b - trim)
    return E / d if d > 0 else float("nan")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--mode", choices=["direct", "predict"], default="direct")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./bench_mac_pm")
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target_s", type=float, default=20.0, help="approx. duration of each repetition")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--idle_pre", type=float, default=20.0)
    ap.add_argument("--gap", type=float, default=10.0)
    ap.add_argument("--interval_ms", type=int, default=100)
    ap.add_argument("--pm_cmd", default=None, help="testing only: replacement command for powermetrics")
    args = ap.parse_args()

    import tensorflow as tf
    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    tag = f"{args.name}_{args.mode}_{args.device}_pm"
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

    # warm-up and choose number of passes so that each repetition lasts ~target_s
    for i in range(args.warmup):
        infer(X[i % n])
    t = time.perf_counter()
    for i in range(200):
        infer(X[i % n])
    lat_est = (time.perf_counter() - t) / 200
    passes = max(1, math.ceil(args.target_s / (lat_est * n)))
    print(f"warm-up latency {lat_est * 1e3:.3f} ms -> {passes} pass(es) of {n} images per repetition")

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": sh("sysctl -n machdep.cpu.brand_string"), "hw_model": sh("sysctl -n hw.model"),
        "power_source": sh("pmset -g batt | head -1"), "tensorflow": tf.__version__,
        "visible_devices": [d.name for d in tf.config.get_visible_devices()],
        "running_as_root": (os.geteuid() == 0) if hasattr(os, "geteuid") else None,
        "powermetrics_cmd": " ".join(args.pm_cmd.split() if args.pm_cmd else
                                     ["powermetrics", "-i", str(args.interval_ms), "--samplers", "cpu_power"]),
        "passes": passes, "mode": args.mode, "device": args.device,
    }

    pm = PowerMetrics(args.interval_ms, args.pm_cmd.split() if args.pm_cmd else None)
    pm.start()
    events = []
    a = time.perf_counter()
    time.sleep(args.idle_pre)
    events.append(("idle_pre", a, time.perf_counter()))

    reps, preds_first = [], None
    for r in range(args.reps):
        a = time.perf_counter()
        time.sleep(args.gap)
        events.append((f"gap_{r}", a, time.perf_counter()))
        lat = np.empty(passes * n)
        preds = np.empty(n)
        k = 0
        t0 = time.perf_counter()
        for ps in range(passes):
            for i in range(n):
                s = time.perf_counter()
                p = infer(X[i])
                lat[k] = time.perf_counter() - s
                k += 1
                if ps == 0:
                    preds[i] = p
        t1 = time.perf_counter()
        events.append((f"rep_{r}", t0, t1))
        if preds_first is None:
            preds_first = preds.copy()
        reps.append({"rep": r, "t_start": t0, "t_end": t1, "duration_s": t1 - t0, "n_inferences": k,
                     "lat_ms_mean": float(lat.mean() * 1e3), "lat_ms_std": float(lat.std() * 1e3),
                     "lat_ms_p50": float(np.percentile(lat, 50) * 1e3),
                     "lat_ms_p95": float(np.percentile(lat, 95) * 1e3)})
        print(f"  rep {r}: {t1 - t0:.2f} s, {lat.mean() * 1e3:.3f} ms/inf")
    a = time.perf_counter()
    time.sleep(args.gap)
    events.append((f"gap_{args.reps}", a, time.perf_counter()))

    S, t0s, t1s = pm.stop()
    if len(S) < 10:
        raise SystemExit(f"Only {len(S)} powermetrics samples parsed ({pm.raw_lines} lines read). "
                         "Is the script running with sudo?")
    P = {"combined": S[:, 4] / 1000.0, "cpu": S[:, 1] / 1000.0, "gpu": S[:, 2] / 1000.0, "ane": S[:, 3] / 1000.0}
    ev = {nm: (x0, x1) for nm, x0, x1 in events}

    for rp in reps:
        r = rp["rep"]
        for comp, Pw in P.items():
            E, cov = window_energy(t0s, t1s, Pw, rp["t_start"], rp["t_end"])
            idle = np.nanmean([mean_power(t0s, t1s, Pw, *ev[f"gap_{r}"]),
                               mean_power(t0s, t1s, Pw, *ev[f"gap_{r + 1}"])])
            rp[f"{comp}_power_w"] = E / rp["duration_s"]
            rp[f"{comp}_idle_w"] = float(idle)
            rp[f"{comp}_gross_mwh_per_1000"] = E / 3.6 / rp["n_inferences"] * 1000
            rp[f"{comp}_net_mwh_per_1000"] = (E - idle * rp["duration_s"]) / 3.6 / rp["n_inferences"] * 1000
            rp["window_coverage"] = cov / rp["duration_s"]

    e = preds_first - y

    def agg(key):
        v = np.array([rp[key] for rp in reps], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}

    keys = ["lat_ms_mean", "lat_ms_p50", "duration_s"] + \
        [f"{c}_{q}" for c in P for q in ["power_w", "idle_w", "gross_mwh_per_1000", "net_mwh_per_1000"]]
    summary = {
        "tag": tag, "settings": vars(args), "env": env,
        "error": {"mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                  "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))},
        "aggregate": {k: agg(k) for k in keys},
        "idle_pre_combined_w": mean_power(t0s, t1s, P["combined"], *ev["idle_pre"]),
        "n_pm_samples": int(len(S)),
        "pm_interval_ms_median": float(np.median(S[:, 0])),
        "repetitions": reps,
        "events": [{"name": a, "t0": b, "t1": c} for a, b, c in events],
        "ground_truth": y.tolist(), "predictions": preds_first.tolist(),
    }
    with open(out_dir / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(out_dir / f"{tag}_powermetrics_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_start_s", "t_end_s", "elapsed_ms", "cpu_mw", "gpu_mw", "ane_mw", "combined_mw", "arrival_s"])
        for i in range(len(S)):
            w.writerow([t0s[i], t1s[i], *S[i, :5], S[i, 5]])

    A = summary["aggregate"]
    print(f"\nError: MSE {summary['error']['mse']:.4f}")
    print(f"Latency  {A['lat_ms_p50']['median']:.3f} ms (p50)")
    print(f"Combined power {A['combined_power_w']['median']:.3f} W, idle {A['combined_idle_w']['median']:.3f} W")
    print(f"Gross {A['combined_gross_mwh_per_1000']['median']:.3f} mWh/1000, "
          f"Net {A['combined_net_mwh_per_1000']['median']:.3f} mWh/1000 (CPU+GPU+ANE)")
    print(f"powermetrics: {len(S)} samples, median interval {summary['pm_interval_ms_median']:.1f} ms")
    print(f"Saved: {out_dir / (tag + '_summary.json')}")


if __name__ == "__main__":
    main()
