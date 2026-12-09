# Raw data

| Folder | Files per run | Content |
|---|---|---|
| `rpi5_tc66/` | `<model>_<akida|keras_cpu>_summary.json`, `_tc66_raw.csv`, `_console.txt` | settings, environment, per-repetition latency/energy, per-sample predictions and labels; raw TC66 samples (t, V, A, W, accumulator) |
| `mac_powermetrics/` | `<model>_<direct|predict>_<cpu|gpu>_pm_summary.json`, `_powermetrics_raw.csv` | as above; raw powermetrics samples (start/end time, CPU/GPU/ANE/combined mW) |
| `mac_codecarbon/` | `<model>_<mode>_<device>_summary.json`, `_codecarbon.csv` | CodeCarbon comparison runs (one CSV row per idle gap / repetition), CodeCarbon's default 15 s interval, repetitions of at least 60 s, 30 s gaps |
| `mac_codecarbon_short/` | same | first CodeCarbon campaign with a 1 s interval and 2 to 32 s repetitions, shorter than CodeCarbon's measurement cycle on Apple Silicon; superseded by `mac_codecarbon/`, kept for traceability |
| `conversion/` | `<model>_diagnosis.json`, `<model>_conversion_check.json` | predictions of float32 / quantized Keras / Akida stages; HW vs SW check and MD5 of the deployed .fbz |
| `mac_initial_campaign/` | `<model>_float32_unified_benchmark_results.json` | initial per-sample `predict()` + CodeCarbon runs (reconciliation table only). `energy_per_sample_mwh` in these files is Wh per 1,000 samples |

All timestamps are `time.perf_counter()` seconds of the machine that ran the benchmark.
