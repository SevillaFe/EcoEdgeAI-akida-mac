# Changelog

## v2.0 (December 2026): revised measurement pipeline

This version accompanies the resubmitted paper. Results of v1 should not be used.

### Fixed
- **Akida input scaling.** v1 converted the models without `input_scaling`, so the deployed models received inputs 255× larger than in training. `02_conversion/convert_fixed.py` converts with `input_scaling=(255, 0)` and checks that the hardware outputs equal the Akida software simulator.
- **QAT pipeline.** In v1 the QAT step modified the quantized model in place, so the "PTQ" and "QAT" binaries were generated from the same weights (identical MD5). QAT has been removed from the study.
- **Mac baseline.** v1 timed one `model.predict()` call per image (framework overhead of ~25 ms per call). The benchmarks now use a compiled direct call; `predict()` is kept only to quantify its effect.
- **Energy measurement on the Mac.** CodeCarbon is replaced by Apple's `powermetrics` (single process, 100 ms sampling, energy integrated within each window). CodeCarbon is kept as a comparison, run with its default 15 s interval and repetitions of at least 60 s.
- **Energy protocol.** Five repetitions per configuration, adjacent idle gaps, gross and net energy, time alignment of the power traces (see `docs/measurement_protocol.md`).
- **Statistics.** v1 `statistical_analysis_paper_v2.py` generated samples from summary statistics (`np.random.normal`) and ran tests on them. It has been removed. `compute_results.py` uses only measured data.

### Added
- RPi5 CPU baseline measured with the same TC66 meter as Akida.
- `02_conversion/diagnose_conversion.py`: float32 vs quantized Keras vs Akida on the evaluation images.
- `04_analysis/compute_results.py`: single source of all tables, statistics and figures.
- Raw data of every run in `raw/`.
- Pinned requirements for the RPi5 (`requirements_rpi5.txt`) and the analysis environment.

### Removed
- `02_quantization/quantize_and_convert_rpi5.py` (no input scaling, QAT in place) → replaced by `02_conversion/`.
- `03_benchmarking/unified_benchmark_akida.py`, `unified_benchmark_mac.py` → replaced by `03_benchmark/`.
- `04_analysis/statistical_analysis_paper_v2.py`, `extract_akida_std.py`, `extract_mac_std.py`, `generate_all_figures_final.py` → replaced by `compute_results.py`.
