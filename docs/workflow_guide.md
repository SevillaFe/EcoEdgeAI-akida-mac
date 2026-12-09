# Workflow guide

## 0. Environments
- Mac: `pip install -r requirements_mac.txt`
- RPi5: Akida PCIe driver installed (`lsmod | grep akida` shows `akida_pcie`, `akida devices` shows `PCIe/NSoC_v2/0`), then `pip install -r requirements_rpi5.txt`
- Analysis: `pip install -r requirements_analysis.txt`

## 1. Training (Mac)
```bash
python 01_training/train_float32_mac.py --model all --data_dir data/udacity \
    --output_dir models_raw --result_dir training_results \
    --batch_size 64 --epochs 10 --learning_rate 1e-4
```
Copy `<name>_float32.h5` of each model to `models/<name>/` and transfer `models/` and `data/` to the RPi5.

## 2. Quantization and conversion (RPi5 + Akida)
```bash
bash 02_conversion/run_conversion.sh
```
Creates `<name>_q4_cnn2snn.h5` (if missing) and `<name>_q4_ptq_scaled_akida.fbz`, and writes
`raw/conversion/<name>_diagnosis.json` and `<name>_conversion_check.json`.
Check in the console that `hw_vs_sw_max_abs_diff` is 0 and that the Akida MSE is close to the quantized Keras MSE.

## 3. RPi5 benchmarks (Akida + CPU, TC66)
Connect the TC66 between the supply and the RPi5 (`ls -l /dev/ttyACM0`; the user must be in the `dialout` group).
```bash
bash 03_benchmark/rpi5/run_rpi5.sh
```

## 4. Mac benchmarks
```bash
bash 03_benchmark/mac/run_mac.sh               # powermetrics
bash 03_benchmark/mac/run_mac.sh codecarbon    # CodeCarbon comparison, 12 configurations, ~2 h
bash 03_benchmark/mac/run_mac.sh codecarbon laksnet_direct_cpu   # a single configuration, ~9 min
```
Transfer the `raw/` folders of both machines into one copy of the repository.

## 5. Analysis
```bash
bash 04_analysis/run_analysis.sh
```
