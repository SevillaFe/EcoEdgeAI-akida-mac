#!/usr/bin/env python3
"""
Step 3 - Energy/latency benchmark on RPi5 with the TC66 USB meter (corrected protocol).

Backends
  --backend akida      : .fbz on the Akida NPU (hw_only mapping), uint8 input
  --backend keras_cpu  : float32 .h5 on the RPi5 CPU (TensorFlow, compiled call),
                         input float [0,1]. Same board, same meter: hardware-fair
                         reference for the NPU.

Protocol (one continuous TC66 recording per model):
  [idle_pre s] -> warmup -> rep 1 -> [gap s] -> rep 2 -> ... -> rep R -> [idle_post s]
  Each repetition = `passes` x 1000 images, batch size 1.

Energy per repetition
  gross = integral of sampled power strictly inside [t_start, t_end]
          (trapezoid, endpoints linearly interpolated, same clock as inference)
  idle  = mean sampled power in the idle segments adjacent to that repetition
          (first/last second of each idle segment discarded)
  net   = gross - idle * duration
The TC66 1 mWh accumulator is stored for reference only.

All raw TC66 samples and event timestamps are saved, so every number can be
recomputed later.

Usage
  python benchmark_rpi5_tc66.py --backend akida --name pilotnet \
      --model ./akida_fixed/pilotnet_q4_ptq_scaled_akida.fbz \
      --data_dir <dataset> --out_dir ./bench_rpi5 --tc66_port /dev/ttyACM0

  python benchmark_rpi5_tc66.py --backend keras_cpu --name pilotnet \
      --model <dir>/pilotnet_float32_best.h5 \
      --data_dir <dataset> --out_dir ./bench_rpi5 --tc66_port /dev/ttyACM0
"""

import argparse
import csv
import json
import os
import platform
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
# Data (identical selection/preprocessing to the original benchmarks)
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
    out = []
    for p in paths:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)[60:-25, :]
        out.append(cv2.resize(img, (200, 66), interpolation=cv2.INTER_LINEAR).astype(np.uint8))
    return np.stack(out)


# --------------------------------------------------------------------------
# TC66 recorder (all timestamps with time.perf_counter, same clock as inference)
# --------------------------------------------------------------------------

class TC66Recorder:
    def __init__(self, port, interval=0.1):
        from TC66C import TC66C
        self.dev = TC66C(port)
        self.interval = interval
        self.samples = []      # (t, V, I, P, G0_mWh, temp)
        self._run = False
        self._lock = threading.Lock()
        d = self.dev.Poll()
        self.info = {"name": d.Name, "version": d.Version, "sn": int(d.SN)}

    def _loop(self):
        while self._run:
            t0 = time.perf_counter()
            try:
                d = self.dev.Poll()
                t = time.perf_counter()
                with self._lock:
                    self.samples.append((0.5 * (t0 + t), d.Volt, d.Current, d.Power,
                                         d.G0_mWh, d.Temp))
            except Exception as e:  # keep going, record the gap
                print(f"  ! TC66 poll error: {e}")
            dt = time.perf_counter() - t0
            if dt < self.interval:
                time.sleep(self.interval - dt)

    def start(self):
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self):
        self._run = False
        self._th.join(timeout=3)
        return np.array(self.samples, dtype=np.float64)


def integrate(t, p, a, b):
    """Trapezoid integral of p(t) over [a, b] in joules, endpoints interpolated."""
    inside = (t > a) & (t < b)
    tt = np.concatenate([[a], t[inside], [b]])
    pp = np.concatenate([[np.interp(a, t, p)], p[inside], [np.interp(b, t, p)]])
    return float(np.trapz(pp, tt)), int(inside.sum())


def mean_power(t, p, a, b, trim=1.0):
    m = (t > a + trim) & (t < b - trim)
    return (float(p[m].mean()), float(p[m].std()), int(m.sum())) if m.any() else (float("nan"), float("nan"), 0)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

def make_akida(model_path):
    import akida
    devs = akida.devices()
    if not devs:
        raise SystemExit("No Akida device found (check 'akida devices').")
    m = akida.Model(str(model_path))
    m.map(devs[0], hw_only=True)

    def infer(x_u8_single):
        return float(np.asarray(m.predict(x_u8_single[None])).ravel()[0])

    meta = {"akida": akida.__version__, "device": str(devs[0]),
            "layers": len(m.layers), "input_dtype": "uint8 [0,255]"}
    try:
        import cnn2snn
        meta["cnn2snn"] = cnn2snn.__version__
    except Exception:
        pass
    return infer, meta, "uint8"


def make_keras_cpu(model_path):
    import tensorflow as tf
    model = tf.keras.models.load_model(str(model_path), compile=False)
    fn = tf.function(lambda x: model(x, training=False),
                     input_signature=[tf.TensorSpec([1, 66, 200, 3], tf.float32)])

    def infer(x_f_single):
        return float(fn(x_f_single[None]).numpy().ravel()[0])

    meta = {"tensorflow": tf.__version__, "call": "tf.function(model(x, training=False))",
            "threads_intra": tf.config.threading.get_intra_op_parallelism_threads(),
            "input_dtype": "float32 [0,1]"}
    return infer, meta, "float"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["akida", "keras_cpu"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./bench_rpi5")
    ap.add_argument("--tc66_port", default="/dev/ttyACM0")
    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--passes", type=int, default=3, help="passes over the 1000 images per repetition")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--idle_pre", type=float, default=30.0)
    ap.add_argument("--gap", type=float, default=10.0)
    ap.add_argument("--idle_post", type=float, default=30.0)
    ap.add_argument("--poll_interval", type=float, default=0.1)
    args = ap.parse_args()

    tag = f"{args.name}_{args.backend}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {tag} ===")
    paths, y = load_validation_split(args.data_dir, args.num_samples)
    x_u8 = load_uint8_images(paths)
    x_f = x_u8.astype(np.float32) / 255.0
    n = len(y)

    infer, meta, kind = make_akida(args.model) if args.backend == "akida" else make_keras_cpu(args.model)
    X = x_u8 if kind == "uint8" else x_f

    rec = TC66Recorder(args.tc66_port, args.poll_interval)
    print(f"TC66: {rec.info}")

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu_governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "temp_start": sh("vcgencmd measure_temp"),
        "throttled_start": sh("vcgencmd get_throttled"),
        **meta,
    }

    events = []
    rec.start()
    t_rec0 = time.perf_counter()
    print(f"Idle (pre) {args.idle_pre:.0f} s ...")
    time.sleep(args.idle_pre)
    events.append(("idle_pre", t_rec0, time.perf_counter()))

    for i in range(args.warmup):
        infer(X[i % n])

    reps = []
    preds_first = None
    for r in range(args.reps):
        g0 = time.perf_counter()
        time.sleep(args.gap)
        events.append((f"gap_{r}", g0, time.perf_counter()))

        lat = np.empty(args.passes * n)
        preds = np.empty(n)
        t_start = time.perf_counter()
        k = 0
        for ps in range(args.passes):
            for i in range(n):
                a = time.perf_counter()
                p = infer(X[i])
                lat[k] = time.perf_counter() - a
                k += 1
                if ps == 0:
                    preds[i] = p
        t_end = time.perf_counter()
        events.append((f"rep_{r}", t_start, t_end))
        if preds_first is None:
            preds_first = preds.copy()
        reps.append({"rep": r, "t_start": t_start, "t_end": t_end,
                     "duration_s": t_end - t_start, "n_inferences": int(k),
                     "lat_ms_mean": float(lat.mean() * 1e3), "lat_ms_std": float(lat.std() * 1e3),
                     "lat_ms_p50": float(np.percentile(lat, 50) * 1e3),
                     "lat_ms_p95": float(np.percentile(lat, 95) * 1e3),
                     "preds_identical_to_rep0": bool(np.array_equal(preds, preds_first))})
        print(f"  rep {r}: {t_end - t_start:.2f} s, {lat.mean() * 1e3:.3f} ms/inf")

    g0 = time.perf_counter()
    time.sleep(args.gap)
    events.append((f"gap_{args.reps}", g0, time.perf_counter()))
    p0 = time.perf_counter()
    print(f"Idle (post) {args.idle_post:.0f} s ...")
    time.sleep(args.idle_post)
    events.append(("idle_post", p0, time.perf_counter()))
    S = rec.stop()
    env["temp_end"] = sh("vcgencmd measure_temp")
    env["throttled_end"] = sh("vcgencmd get_throttled")

    t, P, G0 = S[:, 0], S[:, 3], S[:, 4]
    dts = np.diff(t)
    # how often the meter value actually changes (device refresh vs our polling)
    changes = np.flatnonzero(np.diff(P) != 0)
    env["tc66_poll_hz"] = float(1.0 / np.median(dts)) if len(dts) else float("nan")
    env["tc66_value_change_hz"] = float(len(changes) / (t[-1] - t[0])) if len(t) > 1 else float("nan")

    ev = {name: (a, b) for name, a, b in events}
    idle_pre = mean_power(t, P, *ev["idle_pre"])
    idle_post = mean_power(t, P, *ev["idle_post"])
    for rp in reps:
        r = rp["rep"]
        E_j, n_in = integrate(t, P, rp["t_start"], rp["t_end"])
        before = mean_power(t, P, *ev[f"gap_{r}"])
        after = mean_power(t, P, *ev[f"gap_{r + 1}"])
        p_idle = np.nanmean([before[0], after[0]])
        dur = rp["duration_s"]
        inside = (t > rp["t_start"]) & (t < rp["t_end"])
        rp.update({
            "tc66_samples_inside": n_in,
            "power_mean_w": float(P[inside].mean()) if n_in else float("nan"),
            "idle_before_w": before[0], "idle_after_w": after[0], "idle_ref_w": float(p_idle),
            "gross_energy_j": E_j,
            "gross_mwh_per_1000": E_j / 3.6 / rp["n_inferences"] * 1000,
            "net_energy_j": E_j - p_idle * dur,
            "net_mwh_per_1000": (E_j - p_idle * dur) / 3.6 / rp["n_inferences"] * 1000,
            "accumulator_delta_mwh": float(np.interp(rp["t_end"], t, G0) - np.interp(rp["t_start"], t, G0)),
        })

    def err_metrics(p):
        e = p - y
        return {"mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                "pearson_r": float(np.corrcoef(y, p)[0, 1])}

    def agg(key):
        v = np.array([rp[key] for rp in reps], dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):
            return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max())}

    summary = {
        "tag": tag, "backend": args.backend, "model": str(args.model),
        "settings": vars(args), "env": env, "tc66": rec.info,
        "idle_pre_w": idle_pre, "idle_post_w": idle_post,
        "error": err_metrics(preds_first),
        "aggregate": {k: agg(k) for k in ["lat_ms_mean", "power_mean_w", "idle_ref_w",
                                          "gross_mwh_per_1000", "net_mwh_per_1000",
                                          "accumulator_delta_mwh", "duration_s"]},
        "repetitions": reps,
        "events": [{"name": a, "t0": b, "t1": c} for a, b, c in events],
        "ground_truth": y.tolist(),
        "predictions": preds_first.tolist(),
    }
    with open(out_dir / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(out_dir / f"{tag}_tc66_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "volt_v", "current_a", "power_w", "g0_mwh", "temp_c"])
        w.writerows(S.tolist())

    a = summary["aggregate"]
    print(f"\nError: MSE {summary['error']['mse']:.4f}  R2 {summary['error']['r2']:.3f}")
    print(f"Latency   {a['lat_ms_mean']['mean']:.3f} ± {a['lat_ms_mean']['std']:.3f} ms")
    print(f"Power     {a['power_mean_w']['mean']:.3f} W (idle {a['idle_ref_w']['mean']:.3f} W)")
    print(f"Gross     {a['gross_mwh_per_1000']['mean']:.3f} ± {a['gross_mwh_per_1000']['std']:.3f} mWh / 1000 inf")
    print(f"Net       {a['net_mwh_per_1000']['mean']:.3f} ± {a['net_mwh_per_1000']['std']:.3f} mWh / 1000 inf")
    print(f"TC66 poll {env['tc66_poll_hz']:.1f} Hz, value changes {env['tc66_value_change_hz']:.1f} Hz")
    print(f"Throttled: {env['throttled_start']} -> {env['throttled_end']}")
    print(f"Saved: {out_dir / (tag + '_summary.json')}")


if __name__ == "__main__":
    main()
