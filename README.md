# EcoEdgeAI: Neuromorphic Edge Inference for Steering Regression

Code, raw measurements and analysis for the paper

> **Neuromorphic Edge Inference for Steering Regression: A Controlled Eco-Efficiency Evaluation on Low-Cost Hardware**
> F. Sevilla Martínez, J. Casas-Roma, L. Subirats, R. Parada. Submitted to *IEEE Transactions on Intelligent Vehicles*.

Three compact steering CNNs (PilotNet-, LaksNet- and MiniNet-style, Akida-compatible variants) are executed on:

| Target | Precision | Call | Energy meter (scope) |
|---|---|---|---|
| BrainChip Akida AKD1000 on a Raspberry Pi 5 | int4 (8/4/4) | Akida runtime, batch 1 | TC66 USB-C meter (whole board) |
| Raspberry Pi 5 CPU (Cortex-A76) | float32 | `tf.function(model(x, training=False))`, batch 1 | same TC66 meter (whole board) |
| Apple M1 Pro CPU and GPU | float32 | direct call **and** per-sample `model.predict()` | `powermetrics` (SoC); CodeCarbon for comparison |

## Main results

* 4-bit deployment on Akida raises the validation MSE by **9.9 %, 10.4 % and 21.3 %** (PilotNet, LaksNet, MiniNet); almost all of it is quantization cost (the Akida hardware reproduces the software-simulated quantized model within 2 %).
* On the same RPi5 and meter, Akida adds **about half the incremental power** of the CPU and reduces **idle-subtracted** energy by **9–21 %**, but **whole-board** energy is **not lower** (board idle ≈ 5.3 W; Akida is slower than the CPU for these small models).
* On the M1 Pro, per-sample `model.predict()` inflates conventional-baseline energy by **10–22×** relative to a compiled direct call.

All numbers are produced by `04_analysis/compute_results.py` from the files in `raw/`.

## Repository structure

```
01_training/            train_float32_mac.py           Akida-compatible architectures, float32 training (Mac)
02_conversion/          quantize_ptq.py                4-bit PTQ with cnn2snn (8/4/4)
                        diagnose_conversion.py         float32 vs quantized Keras vs Akida (SW/HW) on the 1000 eval images
                        convert_fixed.py               conversion with input_scaling=(255,0), hw_only mapping, HW==SW check, MD5
                        run_conversion.sh
03_benchmark/rpi5/      benchmark_rpi5_tc66.py         Akida and CPU benchmarks with the TC66 meter
                        TC66C.py                       TC66 serial interface (MIT, (c) 2022 TheHWcave)
                        run_rpi5.sh
03_benchmark/mac/       benchmark_mac_powermetrics.py  M1 Pro, powermetrics (direct / predict, CPU / GPU)
                        benchmark_mac_codecarbon.py    M1 Pro, CodeCarbon (comparison only)
                        run_mac.sh
04_analysis/            compute_results.py             every table, statistic and figure of the paper
                        run_analysis.sh
                        check_manuscript_numbers.py    checks that the manuscript reports the computed values
raw/rpi5_tc66/          per-run summary JSON (per-repetition values, per-sample predictions) + raw TC66 trace CSV
raw/mac_powermetrics/   per-run summary JSON + raw powermetrics samples CSV
raw/mac_codecarbon/     per-run summary JSON + CodeCarbon CSV (one row per segment), 15 s interval, >=60 s repetitions
raw/mac_codecarbon_short/  first CodeCarbon campaign (1 s interval, 2-32 s repetitions), kept for traceability
raw/conversion/         diagnosis and conversion-check JSON (predictions of every stage, MD5 of deployed .fbz)
raw/mac_initial_campaign/  initial predict()+CodeCarbon runs used in the reconciliation table
results/                generated CSV tables and figures/ (PDF)
models/                 see models/README.md
data/                   see data/README.md
docs/                   measurement_protocol.md, workflow_guide.md
```

## Reproducing the analysis (no hardware needed)

```bash
pip install -r requirements_analysis.txt
bash 04_analysis/run_analysis.sh        # rewrites results/*.csv and results/figures/*.pdf
```

## Reproducing the measurements

1. **Train** (Mac): `python 01_training/train_float32_mac.py --data_dir data/udacity --model pilotnet ...` (see `docs/workflow_guide.md`).
2. **Quantize and convert** (RPi5 + Akida): `bash 02_conversion/run_conversion.sh`
3. **Benchmark the RPi5** (Akida + TC66): `bash 03_benchmark/rpi5/run_rpi5.sh`
4. **Benchmark the Mac**: `bash 03_benchmark/mac/run_mac.sh` (and optionally `bash 03_benchmark/mac/run_mac.sh codecarbon`)
5. **Analyse**: `bash 04_analysis/run_analysis.sh`

The measurement protocol (idle gaps, repetitions, gross/net energy, time alignment) is described in `docs/measurement_protocol.md`.

## Important notes

* **Input scaling.** The models are trained on images in [0, 1]; Akida receives uint8 images in [0, 255]. `cnn2snn.convert()` must be called with `input_scaling=(255, 0)`. Without it, conversion and mapping succeed but predictions are unrelated to the labels.
* **Do not benchmark Keras with per-sample `model.predict()`** at batch size 1; it measures framework overhead.
* **Scopes differ**: TC66 = whole RPi5 board (incl. Akida); `powermetrics` = M1 Pro SoC only. Do not compare them in absolute terms.

See `CHANGELOG.md` for the differences with the first version of this repository.

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`). `03_benchmark/rpi5/TC66C.py` is © 2022 TheHWcave, MIT license.
