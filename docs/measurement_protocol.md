# Measurement protocol

## Evaluation set
First 1,000 center-camera frames of the chronological held-out block (last 20 % of the recording, no shuffling), about 75 s of driving. Labels: normalized steering command in [-1, 1] (simulator: ±1 = ±25°). The held-out block was also used for early stopping and checkpoint selection during training (validation set, not an independent test set).

## Definitions (per repetition, window [t0, t1], N inferences)
- **Gross energy** E_gross = (1000/N) ∫ P(t) dt                                [mWh per 1,000 inferences]
- **Net energy**   E_net   = (1000/N) (∫ P(t) dt − P̄_idle (t1 − t0))
- **Incremental power** P_incr = ∫ P(t) dt / (t1 − t0) − P̄_idle
- P̄_idle = mean power of the two adjacent 10 s idle gaps, 1 s trimmed at each end.
- CO2: 0.420 kg CO2-eq/kWh for every platform (1 mWh = 0.420 mg).

## Raspberry Pi 5 (Akida and CPU), TC66
- TC66 between the official 27 W supply and the board → whole board incl. Akida PCIe board.
- Polled at ~10 Hz over `/dev/ttyACM0`; the power value updates at ~2 Hz. Energy = trapezoidal integral of the samples inside the window (linear interpolation at the edges). The internal accumulator (1 mWh resolution) is stored as a check (agreement within ±5 %).
- Sequence: 30 s idle → 50 warm-up inferences → 5 × [10 s gap + 3 passes × 1,000 images] → 10 s gap → 30 s idle.
- CPU: `tf.function(lambda x: model(x, training=False))`, float32, batch 1. Akida: `model.predict()` of the Akida runtime with one uint8 image.

## Apple M1 Pro, powermetrics
- `sudo powermetrics -i 100 --samplers cpu_power`, one process for the whole run; the sample timeline is rebuilt from the "ms elapsed" of each sample. Combined CPU+GPU+ANE power (SoC only).
- Sequence: 20 s idle → 200 warm-up → 5 × [10 s gap + repetition of ~20 s] → 10 s gap. `caffeinate -di`, mains power, other apps closed.
- Modes: direct call (as above) and per-sample `model.predict()`; devices: CPU (GPU hidden) and GPU (Metal).

## CodeCarbon (comparison only)
One `EmissionsTracker` per segment, run as root so that CodeCarbon reads Apple's `powermetrics`. CodeCarbon is designed for session-level accounting: on Apple Silicon each measurement launches `powermetrics` for about 1 s per chip part and extrapolates that power over the measurement interval. The protocol therefore uses CodeCarbon's default interval (`measure_power_secs=15`), repetitions of at least 60 s (passes over the 1,000 images are repeated until 60 s have elapsed; energy is normalized by the actual number of inferences) and 30 s idle gaps. Per-repetition values are taken exactly as CodeCarbon reports them (its own segment durations).

A first campaign with `measure_power_secs=1` and 2 to 32 s repetitions (`raw/mac_codecarbon_short/`) was shorter than one CodeCarbon measurement cycle in several configurations and is kept only for traceability.

## Time alignment
Both meters lag the benchmark timestamps (TC66 +0.45 to +0.65 s; powermetrics timeline −0.50 to −0.55 s). The shift is estimated per run by fitting a two-level (idle/active) step model and the integration windows are shifted accordingly. Effect: < 3 % on gross energy, up to 8 % on net energy. Raw (unshifted) values are kept in the result tables (`*_raw` columns).

## Statistics
- Error: paired bootstrap (10,000 resamples of images) for MSE and relative MSE change; Wilcoxon signed-rank on squared errors; Holm correction over the three architectures.
- Energy/latency: median and range over 5 repetitions; Akida/CPU ratio of medians with bootstrap CI over repetitions; Mann–Whitney U (minimum attainable p = 0.008 with 5 vs 5).
