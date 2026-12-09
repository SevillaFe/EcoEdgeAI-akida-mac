#!/usr/bin/env python3
"""
compute_results.py - single source of every number reported in the revised manuscript.

Inputs (folders produced by the benchmark scripts):
  --rpi5   bench_rpi5/      {model}_{akida|keras_cpu}_summary.json + _tc66_raw.csv
  --macpm  bench_mac_pm/    {model}_{direct|predict}_{cpu|gpu}_pm_summary.json + _powermetrics_raw.csv
  --maccc  bench_mac/       {model}_{direct|predict}_{cpu|gpu}_summary.json + _codecarbon.csv
  --diag   diag_results/    {model}_diagnosis.json  (fp32 / q4-Keras / Akida predictions, step 1)

Outputs (--out):
  error_metrics.csv, error_by_steering_bin.csv, error_paired_tests.csv,
  energy_rpi5.csv, energy_mac_pm.csv, codecarbon_vs_powermetrics.csv, bridge_mac.csv,
  akida_vs_cpu_ratios.csv, eer.csv, alignment_offsets.csv, summary.json
  figures/*.pdf

Conventions
  * energy is reported per 1,000 inferences (mWh/1k); CO2 uses one factor for all
    platforms (0.420 kg CO2e/kWh  ->  1 mWh = 0.420 mg CO2e).
  * gross energy  = integral of measured power inside the inference window.
  * net energy    = gross - (mean idle power of the two adjacent 10 s gaps) x duration.
  * both meters (TC66, powermetrics) report with a lag of about 0.5 s; the lag is
    estimated per run by fitting a two-level (idle/active) step model and the
    integration window is shifted by that lag. Raw (unshifted) values are kept.
  * steering labels are the simulator's normalised command in [-1, 1] (= +/-25 deg).
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ["pilotnet", "laksnet", "mininet"]
NAMES = {"pilotnet": "PilotNet", "laksnet": "LaksNet", "mininet": "MiniNet"}
CO2_MG_PER_MWH = 0.420          # 0.420 kg/kWh = 0.420 mg/mWh
DEG_PER_UNIT = 25.0             # Udacity simulator: steering 1.0 = 25 degrees
N_BOOT = 10_000
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------- helpers
def boot_ci(x, fn=np.mean, n=N_BOOT, alpha=0.05):
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    v = np.array([fn(x[i]) for i in idx])
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def paired_boot_rel(e_ref, e_new, n=N_BOOT):
    """CI of relative MSE change 100*(MSE_new/MSE_ref - 1), paired resampling."""
    sq_r, sq_n = e_ref ** 2, e_new ** 2
    idx = RNG.integers(0, len(sq_r), size=(n, len(sq_r)))
    v = 100 * (sq_n[idx].mean(1) / sq_r[idx].mean(1) - 1)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def err_metrics(y, p):
    e = p - y
    return {"mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
            "mae_deg": float(np.mean(np.abs(e)) * DEG_PER_UNIT),
            "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
            "pearson_r": float(np.corrcoef(y, p)[0, 1]),
            "pred_min": float(p.min()), "pred_max": float(p.max()),
            "n_unique_pred": int(len(np.unique(np.round(p, 6))))}


def step_offset(t_mid, P, windows, grid=np.arange(-1.0, 1.0001, 0.05)):
    best = None
    for off in grid:
        act = np.zeros_like(P, bool)
        for a, b in windows:
            act |= (t_mid - off > a) & (t_mid - off < b)
        if act.sum() < 3 or (~act).sum() < 3:
            continue
        sse = ((P[act] - P[act].mean()) ** 2).sum() + ((P[~act] - P[~act].mean()) ** 2).sum()
        if best is None or sse < best[1]:
            best = (float(off), sse)
    return round(best[0], 2)


def med_rng(v):
    """Median, min and max over repetitions; repetitions without data (NaN) are ignored."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(v)), float(v.min()), float(v.max())


# ---------------------------------------------------------------- TC66 (RPi5)
def tc66_energy(t, P, a, b):
    """Trapezoidal integral of P(t) on [a,b] with linear interpolation at the ends (J)."""
    m = (t > a) & (t < b)
    tt = np.concatenate([[a], t[m], [b]])
    pp = np.concatenate([[np.interp(a, t, P)], P[m], [np.interp(b, t, P)]])
    return float(np.trapezoid(pp, tt))


def rpi5_run(summary_path):
    d = json.load(open(summary_path))
    raw = pd.read_csv(summary_path.replace("_summary.json", "_tc66_raw.csv"))
    t, P = raw.t_s.values, raw.power_w.values
    ev = {e["name"]: (e["t0"], e["t1"]) for e in d["events"]}
    reps = d["repetitions"]
    off = step_offset(t, P, [(r["t_start"], r["t_end"]) for r in reps])
    rows = []
    for r in reps:
        k = r["rep"]
        a, b = r["t_start"] + off, r["t_end"] + off
        E = tc66_energy(t, P, a, b)
        idle = []
        for g in (f"gap_{k}", f"gap_{k + 1}"):
            if g in ev:
                g0, g1 = ev[g][0] + off + 1.0, ev[g][1] + off - 1.0
                idle.append(tc66_energy(t, P, g0, g1) / (g1 - g0))
        idle_w = float(np.mean(idle))
        dur = r["t_end"] - r["t_start"]
        n = r["n_inferences"]
        rows.append({
            "rep": k, "n_inferences": n, "duration_s": dur,
            "lat_ms_mean": r["lat_ms_mean"], "lat_ms_p50": r["lat_ms_p50"],
            "lat_ms_p95": r["lat_ms_p95"], "lat_ms_std": r["lat_ms_std"],
            "power_w": E / dur, "idle_w": idle_w, "incr_power_w": E / dur - idle_w,
            "gross_mwh_1k": E / 3.6 / n * 1000,
            "net_mwh_1k": (E - idle_w * dur) / 3.6 / n * 1000,
            "gross_mwh_1k_raw": r["gross_mwh_per_1000"], "net_mwh_1k_raw": r["net_mwh_per_1000"],
            "accumulator_delta_mwh": r.get("accumulator_delta_mwh"),
        })
    return d, pd.DataFrame(rows), off


# ---------------------------------------------------------------- powermetrics (Mac)
def mac_pm_run(summary_path):
    d = json.load(open(summary_path))
    raw = pd.read_csv(summary_path.replace("_summary.json", "_powermetrics_raw.csv"))
    t0, t1 = raw.t_start_s.values, raw.t_end_s.values
    P = raw.combined_mw.values / 1000.0
    ev = {e["name"]: (e["t0"], e["t1"]) for e in d["events"]}
    reps = d["repetitions"]
    off = step_offset((t0 + t1) / 2, P, [(r["t_start"], r["t_end"]) for r in reps])

    def E(a, b):
        return float(np.sum(np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) * P))

    rows = []
    for r in reps:
        k = r["rep"]
        a, b = r["t_start"] + off, r["t_end"] + off
        e = E(a, b)
        idle = [E(ev[g][0] + off + 1, ev[g][1] + off - 1) / (ev[g][1] - ev[g][0] - 2)
                for g in (f"gap_{k}", f"gap_{k + 1}") if g in ev]
        idle_w = float(np.mean(idle))
        dur = r["t_end"] - r["t_start"]
        n = r["n_inferences"]
        rows.append({
            "rep": k, "n_inferences": n, "duration_s": dur,
            "lat_ms_mean": r["lat_ms_mean"], "lat_ms_p50": r["lat_ms_p50"],
            "lat_ms_p95": r["lat_ms_p95"], "lat_ms_std": r["lat_ms_std"],
            "power_w": e / dur, "idle_w": idle_w, "incr_power_w": e / dur - idle_w,
            "gross_mwh_1k": e / 3.6 / n * 1000, "net_mwh_1k": (e - idle_w * dur) / 3.6 / n * 1000,
            "gross_mwh_1k_raw": r["combined_gross_mwh_per_1000"],
            "cpu_w": r["cpu_power_w"], "gpu_w": r["gpu_power_w"],
        })
    return d, pd.DataFrame(rows), off


# ---------------------------------------------------------------- CodeCarbon (Mac)
def mac_cc_run(csv_path, n_inf):
    """Per-repetition values exactly as CodeCarbon reports them (its own segment durations).
    n_inf: inferences per repetition (scalar or one value per repetition)."""
    tag = os.path.basename(csv_path).replace("_codecarbon.csv", "")
    c = pd.read_csv(csv_path)
    c["seg"] = c.project_name.str.replace(tag + "_", "", regex=False)
    # keep the last row per segment (a segment repeated after a CodeCarbon retry appears twice)
    c = c.groupby("seg", sort=False).tail(1)
    reps = c[c.seg.str.startswith("rep")]
    gaps = c[c.seg.str.startswith("gap")]
    if len(reps) == 0:
        return None
    n_inf = np.broadcast_to(np.asarray(n_inf, float), (len(reps),))
    j = lambda s: s * 3.6e6
    cg_rep = j(reps.cpu_energy + reps.gpu_energy)
    idle_cg = float(np.median(j(gaps.cpu_energy + gaps.gpu_energy) / gaps.duration))
    idle_tot = float(np.median(j(gaps.energy_consumed) / gaps.duration))
    return pd.DataFrame({
        "gross_cg_mwh_1k": cg_rep.values / 3.6 / n_inf * 1000,
        "net_cg_mwh_1k": (cg_rep.values - idle_cg * reps.duration.values) / 3.6 / n_inf * 1000,
        "net_total_mwh_1k": (j(reps.energy_consumed).values - idle_tot * reps.duration.values) / 3.6 / n_inf * 1000,
        "gross_total_mwh_1k": j(reps.energy_consumed).values / 3.6 / n_inf * 1000,
        "cpu_w": reps.cpu_power.values, "gpu_w": reps.gpu_power.values, "ram_w": reps.ram_power.values,
        "idle_cg_w": idle_cg, "idle_total_w": idle_tot, "cc_duration_s": reps.duration.values,
    })


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpi5", required=True)
    ap.add_argument("--macpm", required=True)
    ap.add_argument("--maccc", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--initial", default=None,
                    help="folder with the initial-campaign Mac JSONs ({model}_float32_unified_benchmark_results.json)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    S = {}

    # ---------------- error -------------------------------------------------
    err_rows, bin_rows, test_rows = [], [], []
    preds = {}
    for m in MODELS:
        dg = json.load(open(Path(args.diag) / f"{m}_diagnosis.json"))
        y = np.array(dg["ground_truth"], float)
        ak = json.load(open(Path(args.rpi5) / f"{m}_akida_summary.json"))
        cp = json.load(open(Path(args.rpi5) / f"{m}_keras_cpu_summary.json"))
        assert np.allclose(ak["ground_truth"], y) and np.allclose(cp["ground_truth"], y)
        p = {"fp32": np.array(cp["predictions"], float),
             "q4_sim": np.array(dg["predictions"]["B_q4_keras"], float),
             "akida": np.array(ak["predictions"], float)}
        assert np.max(np.abs(p["fp32"] - np.array(dg["predictions"]["A_fp32"]))) < 1e-4
        preds[m] = (y, p)
        for k, v in p.items():
            r = {"model": m, "variant": k, **err_metrics(y, v)}
            r["mse_ci_lo"], r["mse_ci_hi"] = boot_ci((v - y) ** 2)
            err_rows.append(r)
        # baselines
        if m == MODELS[0]:
            for nm, c in (("zero", 0.0), ("mean", float(y.mean()))):
                err_rows.append({"model": "baseline", "variant": f"constant_{nm}",
                                 "mse": float(np.mean((y - c) ** 2)),
                                 "mae": float(np.mean(np.abs(y - c))),
                                 "mae_deg": float(np.mean(np.abs(y - c)) * DEG_PER_UNIT), "r2": float(1 - np.sum((y - c) ** 2) / np.sum((y - y.mean()) ** 2))})
        # paired tests vs fp32
        e0 = p["fp32"] - y
        for k in ("q4_sim", "akida"):
            e1 = p[k] - y
            lo, hi = paired_boot_rel(e0, e1)
            w = stats.wilcoxon(e1 ** 2, e0 ** 2, alternative="two-sided")
            d_sq = e1 ** 2 - e0 ** 2
            test_rows.append({"model": m, "comparison": f"{k}_vs_fp32",
                              "dmse_pct": 100 * (np.mean(e1 ** 2) / np.mean(e0 ** 2) - 1),
                              "ci_lo": lo, "ci_hi": hi, "wilcoxon_W": float(w.statistic),
                              "wilcoxon_p": float(w.pvalue), "n": len(y),
                              "median_dsq": float(np.median(d_sq))})
        # akida vs q4 simulation: same quantised model, different execution
        e_s, e_a = p["q4_sim"] - y, p["akida"] - y
        lo, hi = paired_boot_rel(e_s, e_a)
        test_rows.append({"model": m, "comparison": "akida_vs_q4_sim",
                          "dmse_pct": 100 * (np.mean(e_a ** 2) / np.mean(e_s ** 2) - 1),
                          "ci_lo": lo, "ci_hi": hi, "wilcoxon_W": np.nan, "wilcoxon_p": np.nan,
                          "n": len(y), "median_dsq": float(np.median(e_a ** 2 - e_s ** 2)),
                          "pearson_pred": float(np.corrcoef(p["q4_sim"], p["akida"])[0, 1])})
        # error by steering bin
        bins = [("straight |y|<0.1", np.abs(y) < 0.1), ("moderate 0.1<=|y|<0.4", (np.abs(y) >= 0.1) & (np.abs(y) < 0.4)),
                ("sharp |y|>=0.4", np.abs(y) >= 0.4)]
        for bn, msk in bins:
            row = {"model": m, "bin": bn, "n": int(msk.sum()),
                   "mse_zero": float(np.mean(y[msk] ** 2))}
            for k, v in p.items():
                row[f"mse_{k}"] = float(np.mean((v[msk] - y[msk]) ** 2))
                row[f"mae_deg_{k}"] = float(np.mean(np.abs(v[msk] - y[msk])) * DEG_PER_UNIT)
            bin_rows.append(row)
    E = pd.DataFrame(err_rows); E.to_csv(out / "error_metrics.csv", index=False)
    B = pd.DataFrame(bin_rows); B.to_csv(out / "error_by_steering_bin.csv", index=False)
    T = pd.DataFrame(test_rows); T.to_csv(out / "error_paired_tests.csv", index=False)

    # ---------------- RPi5 energy ------------------------------------------
    rp_rows, offs = [], []
    rp_reps = {}
    for f in sorted(glob.glob(str(Path(args.rpi5) / "*_summary.json"))):
        d, df, off = rpi5_run(f)
        m, be = d["settings"]["name"], d["backend"]
        rp_reps[(m, be)] = df
        offs.append({"run": d["tag"], "meter": "TC66", "offset_s": off})
        row = {"model": m, "backend": be, "n_reps": len(df), "n_inf_per_rep": int(df.n_inferences.iloc[0])}
        for c in ["gross_mwh_1k", "net_mwh_1k", "power_w", "idle_w", "incr_power_w", "lat_ms_mean",
                  "lat_ms_p50", "lat_ms_p95", "lat_ms_std", "gross_mwh_1k_raw", "net_mwh_1k_raw"]:
            row[c], row[c + "_min"], row[c + "_max"] = med_rng(df[c])
        row["co2_mg_1k_gross"] = row["gross_mwh_1k"] * CO2_MG_PER_MWH
        row["co2_mg_1k_net"] = row["net_mwh_1k"] * CO2_MG_PER_MWH
        rp_rows.append(row)
    R = pd.DataFrame(rp_rows).sort_values(["model", "backend"]); R.to_csv(out / "energy_rpi5.csv", index=False)

    # Akida / CPU ratios with bootstrap over repetitions (ratio of medians)
    ratio_rows = []
    for m in MODELS:
        a, c = rp_reps[(m, "akida")], rp_reps[(m, "keras_cpu")]
        for col in ["gross_mwh_1k", "net_mwh_1k", "incr_power_w", "lat_ms_mean"]:
            av, cv = a[col].values, c[col].values
            bs = [np.median(RNG.choice(av, len(av))) / np.median(RNG.choice(cv, len(cv))) for _ in range(N_BOOT)]
            ratio_rows.append({"model": m, "metric": col, "akida": float(np.median(av)), "cpu": float(np.median(cv)),
                               "ratio": float(np.median(av) / np.median(cv)),
                               "ci_lo": float(np.quantile(bs, .025)), "ci_hi": float(np.quantile(bs, .975)),
                               "mannwhitney_p": float(stats.mannwhitneyu(av, cv).pvalue)})
    Q = pd.DataFrame(ratio_rows); Q.to_csv(out / "akida_vs_cpu_ratios.csv", index=False)

    # ---------------- Mac powermetrics -------------------------------------
    pm_rows = []
    for f in sorted(glob.glob(str(Path(args.macpm) / "*_pm_summary.json"))):
        d, df, off = mac_pm_run(f)
        tag = d["tag"]
        m, mode, dev = tag.split("_")[:3]
        offs.append({"run": tag, "meter": "powermetrics", "offset_s": off})
        row = {"model": m, "mode": mode, "device": dev, "n_reps": len(df),
               "n_inf_per_rep": int(df.n_inferences.iloc[0]), "mse": d["error"]["mse"]}
        for c in ["gross_mwh_1k", "net_mwh_1k", "power_w", "idle_w", "incr_power_w", "lat_ms_mean",
                  "lat_ms_p50", "lat_ms_p95", "lat_ms_std", "cpu_w", "gpu_w", "gross_mwh_1k_raw"]:
            row[c], row[c + "_min"], row[c + "_max"] = med_rng(df[c])
        row["co2_mg_1k_gross"] = row["gross_mwh_1k"] * CO2_MG_PER_MWH
        pm_rows.append(row)
    M = pd.DataFrame(pm_rows).sort_values(["model", "mode", "device"]); M.to_csv(out / "energy_mac_pm.csv", index=False)
    pd.DataFrame(offs).to_csv(out / "alignment_offsets.csv", index=False)

    # ---------------- Mac CodeCarbon ---------------------------------------
    cc_rows = []
    for f in sorted(glob.glob(str(Path(args.maccc) / "*_codecarbon.csv"))):
        tag = os.path.basename(f).replace("_codecarbon.csv", "")
        m, mode, dev = tag.split("_")[:3]
        sj = Path(args.maccc) / f"{tag}_summary.json"
        if not sj.exists():
            cc_rows.append({"model": m, "mode": mode, "device": dev, "status": "failed (no data returned by CodeCarbon)"})
            continue
        sd = json.load(open(sj))
        n_inf = [r["n_inferences"] for r in sd["repetitions"]]
        df = mac_cc_run(f, n_inf)
        row = {"model": m, "mode": mode, "device": dev, "status": "ok", "n_inf_per_rep": int(np.median(n_inf)),
               "measure_power_secs": sd["settings"].get("measure_power_secs", 1.0),
               "min_rep_s": sd["settings"].get("min_rep_s", 0.0),
               "lat_ms_mean": float(np.median([r["lat_ms_mean"] for r in sd["repetitions"]])),
               "cc_hardware": ",".join(sd["codecarbon"]["cc_hardware"])}
        for c in ["gross_cg_mwh_1k", "net_cg_mwh_1k", "gross_total_mwh_1k", "net_total_mwh_1k",
                  "cpu_w", "gpu_w", "ram_w", "cc_duration_s"]:
            row[c], row[c + "_min"], row[c + "_max"] = med_rng(df[c])
        row["idle_cg_w"], row["idle_total_w"] = df.idle_cg_w.iloc[0], df.idle_total_w.iloc[0]
        row["n_reps_valid"] = int(np.isfinite(df.gross_cg_mwh_1k).sum())
        cc_rows.append(row)
    C = pd.DataFrame(cc_rows); C.to_csv(out / "codecarbon_runs.csv", index=False)

    # CodeCarbon vs powermetrics, same model/mode/device
    cmp_rows = []
    for _, r in C[C.status == "ok"].iterrows():
        pm = M[(M.model == r.model) & (M["mode"] == r["mode"]) & (M.device == r.device)]
        if len(pm):
            pm = pm.iloc[0]
            cmp_rows.append({"model": r.model, "mode": r["mode"], "device": r.device,
                             "cc_idle_cpu_gpu_w": r.idle_cg_w, "pm_idle_w": pm.idle_w,
                             "cc_ram_w": r.ram_w, "cc_gpu_w": r.gpu_w, "pm_gpu_w": pm.gpu_w,
                             "cc_gross_cg": r.gross_cg_mwh_1k, "cc_net_cg": r.net_cg_mwh_1k,
                             "cc_n_reps_valid": r.n_reps_valid,
                             "net_diff_pct": 100 * (r.net_cg_mwh_1k / pm.net_mwh_1k - 1),
                             "pm_gross": pm.gross_mwh_1k, "pm_net": pm.net_mwh_1k,
                             "lat_ms_with_cc": r.lat_ms_mean, "lat_ms_with_pm": pm.lat_ms_mean,
                             "latency_slowdown_pct": 100 * (r.lat_ms_mean / pm.lat_ms_mean - 1)})
    pd.DataFrame(cmp_rows).to_csv(out / "codecarbon_vs_powermetrics.csv", index=False)

    # Bridge table (GPU, the device used in the original protocol)
    # initial campaign: per-sample model.predict() + CodeCarbon, idle measured once (10 s) before the run;
    # 'energy_per_sample_mwh' in those files is in Wh per 1,000 samples -> x1000 = mWh/1k
    thesis = {}
    for m in MODELS:
        fj = Path(args.initial) / f"{m}_float32_unified_benchmark_results.json" if args.initial else None
        thesis[m] = (json.load(open(fj))["energy_per_sample_mwh"] * 1000) if fj and fj.exists() else np.nan
    br = []
    for m in MODELS:
        g = lambda mode, dev, col: float(M[(M.model == m) & (M["mode"] == mode) & (M.device == dev)][col].iloc[0])
        ccp = C[(C.model == m) & (C["mode"] == "predict") & (C.device == "gpu")].iloc[0]
        ccd = C[(C.model == m) & (C["mode"] == "direct") & (C.device == "gpu")].iloc[0]
        br.append({"model": m, "original_protocol": thesis[m],
                   "predict_cc_net_cg": ccp.net_cg_mwh_1k, "predict_cc_gross_cg": ccp.gross_cg_mwh_1k,
                   "predict_pm_gpu": g("predict", "gpu", "gross_mwh_1k"), "predict_pm_cpu": g("predict", "cpu", "gross_mwh_1k"),
                   "direct_cc_net_cg": ccd.net_cg_mwh_1k,
                   "direct_pm_gpu": g("direct", "gpu", "gross_mwh_1k"), "direct_pm_cpu": g("direct", "cpu", "gross_mwh_1k"),
                   "predict_over_direct_gpu": g("predict", "gpu", "gross_mwh_1k") / g("direct", "gpu", "gross_mwh_1k"),
                   "predict_over_direct_cpu": g("predict", "cpu", "gross_mwh_1k") / g("direct", "cpu", "gross_mwh_1k"),
                   "lat_predict_gpu": g("predict", "gpu", "lat_ms_mean"), "lat_direct_gpu": g("direct", "gpu", "lat_ms_mean"),
                   "lat_direct_cpu": g("direct", "cpu", "lat_ms_mean")})
    BR = pd.DataFrame(br); BR.to_csv(out / "bridge_mac.csv", index=False)

    # ---------------- EER (RPi5, same meter) -------------------------------
    eer = []
    for m in MODELS:
        for be, var in (("akida", "akida"), ("keras_cpu", "fp32")):
            mse = float(E[(E.model == m) & (E.variant == var)].mse.iloc[0])
            r = R[(R.model == m) & (R.backend == be)].iloc[0]
            eer.append({"model": m, "backend": be, "mse": mse, "gross_mwh_1k": r.gross_mwh_1k, "net_mwh_1k": r.net_mwh_1k,
                        "eer_gross": 1 / (mse * r.gross_mwh_1k), "eer_net": 1 / (mse * r.net_mwh_1k)})
    pd.DataFrame(eer).to_csv(out / "eer.csv", index=False)

    S["n_eval"] = int(len(preds["pilotnet"][0]))
    S["n_sharp"] = int((np.abs(preds["pilotnet"][0]) >= 0.4).sum())
    S["n_straight"] = int((np.abs(preds["pilotnet"][0]) < 0.1).sum())
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    make_figures(out, R, M, BR, E, B, rp_reps, args)
    print("done ->", out)


# ---------------------------------------------------------------- figures
def make_figures(out, R, M, BR, E, B, rp_reps, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    CA, CC = "#C0392B", "#2E86C1"     # Akida, CPU
    x = np.arange(3)

    # Fig A: RPi5 energy per 1k inferences, gross and net, with repetitions
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for ax, col, ttl in ((axs[0], "gross_mwh_1k", "Whole-board (gross)"), (axs[1], "net_mwh_1k", "Idle-subtracted (net)")):
        for j, (be, c, lab) in enumerate((("akida", CA, "RPi5 + Akida (int4)"), ("keras_cpu", CC, "RPi5 CPU (float32)"))):
            med = [R[(R.model == m) & (R.backend == be)][col].iloc[0] for m in MODELS]
            ax.bar(x + (j - .5) * .36, med, .34, color=c, alpha=.85, label=lab)
            for i, m in enumerate(MODELS):
                v = rp_reps[(m, be)][col].values
                ax.scatter(np.full(len(v), i + (j - .5) * .36), v, s=9, color="k", zorder=3)
        ax.set_xticks(x, [NAMES[m] for m in MODELS]); ax.set_title(ttl); ax.set_ylabel("mWh / 1,000 inferences")
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "figures" / "fig_energy_rpi5.pdf"); plt.close(fig)

    # Fig B: latency and incremental power on RPi5
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for j, (be, c, lab) in enumerate((("akida", CA, "RPi5 + Akida"), ("keras_cpu", CC, "RPi5 CPU"))):
        r = [R[(R.model == m) & (R.backend == be)].iloc[0] for m in MODELS]
        axs[0].bar(x + (j - .5) * .36, [q.lat_ms_p50 for q in r], .34, color=c, alpha=.85, label=lab)
        axs[0].errorbar(x + (j - .5) * .36, [q.lat_ms_p50 for q in r],
                        yerr=[[0] * 3, [q.lat_ms_p95 - q.lat_ms_p50 for q in r]], fmt="none", ecolor="k", capsize=3)
        axs[1].bar(x + (j - .5) * .36, [q.incr_power_w for q in r], .34, color=c, alpha=.85, label=lab)
    axs[0].set_ylabel("Latency per inference (ms)\nmedian, whisker = p95"); axs[1].set_ylabel("Power above idle (W)")
    for ax in axs:
        ax.set_xticks(x, [NAMES[m] for m in MODELS])
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "figures" / "fig_latency_power_rpi5.pdf"); plt.close(fig)

    # Fig C: Mac reconciliation ladder (GPU)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    steps = [("original_protocol", "Initial protocol\n(predict + CodeCarbon)"),
             ("predict_pm_gpu", "predict()\n+ powermetrics"),
             ("direct_cc_net_cg", "direct call\n+ CodeCarbon (net)"),
             ("direct_pm_gpu", "direct call\n+ powermetrics")]
    cols = ["#7F8C8D", "#E67E22", "#AF7AC5", "#27AE60"]
    w = .2
    for i, (k, lab) in enumerate(steps):
        ax.bar(x + (i - 1.5) * w, BR[k].values, w, color=cols[i], label=lab)
    ax.set_yscale("log"); ax.set_ylabel("mWh / 1,000 inferences (log scale)")
    ticks = [1, 2, 5, 10, 20, 50]
    ax.set_yticks(ticks, [str(t) for t in ticks]); ax.minorticks_off(); ax.set_ylim(0.8, 60)
    ax.set_xticks(x, [NAMES[m] for m in BR.model])
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "figures" / "fig_mac_reconciliation.pdf"); plt.close(fig)

    # Fig D: error by steering bin
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    for ax, m in zip(axs, MODELS):
        b = B[B.model == m]
        xb = np.arange(len(b))
        ax.bar(xb - .27, b.mse_zero, .26, color="#BDC3C7", label="constant 0")
        ax.bar(xb, b.mse_fp32, .26, color=CC, label="float32")
        ax.bar(xb + .27, b.mse_akida, .26, color=CA, label="Akida int4")
        ax.set_xticks(xb, ["straight", "moderate", "sharp"]); ax.set_title(NAMES[m])
    axs[0].set_ylabel("MSE"); axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "figures" / "fig_error_bins.pdf"); plt.close(fig)

    # Fig E: TC66 power trace example (MiniNet), both backends, aligned to first gap
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 3.8), sharex=True)
    for ax, be, c in ((axs[0], "akida", CA), (axs[1], "keras_cpu", CC)):
        sp = Path(args.rpi5) / f"mininet_{be}_summary.json"
        d = json.load(open(sp)); raw = pd.read_csv(str(sp).replace("_summary.json", "_tc66_raw.csv"))
        t0 = d["events"][0]["t0"]
        ax.plot(raw.t_s - t0, raw.power_w, color=c, lw=.7)
        for r in d["repetitions"]:
            ax.axvspan(r["t_start"] - t0, r["t_end"] - t0, color=c, alpha=.12)
        ax.set_ylabel("W"); ax.set_title(f"MiniNet, {'RPi5 + Akida' if be == 'akida' else 'RPi5 CPU'}", fontsize=9)
    axs[1].set_xlabel("time (s); shaded = inference repetitions")
    fig.savefig(out / "figures" / "fig_tc66_trace_mininet.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
