# Models

Place the models here with this layout (the run scripts expect these names):

```
models/<name>/<name>_float32.h5                 float32 Keras model (training output)
models/<name>/<name>_q4_cnn2snn.h5              4-bit quantized Keras model (quantize_ptq.py)
models/<name>/<name>_q4_ptq_scaled_akida.fbz    deployed Akida model (convert_fixed.py)
```
with `<name>` in `pilotnet`, `laksnet`, `mininet`.

MD5 checksums of the files used in the paper (also in `raw/conversion/<name>_conversion_check.json`):

| Model | `_q4_cnn2snn.h5` (source of conversion) | `_q4_ptq_scaled_akida.fbz` (deployed) |
|---|---|---|
| PilotNet | ffe3707a0ad2fb4fb5232e2553bb8481 | 13dd9a1a807743802b2e1049d9880291 |
| LaksNet  | b0ec32853810c3b6b6735439f867c77e | 2a15035b35b33bf30a3e4b2cb86de85a |
| MiniNet  | 83b02f6a28dac86054d9e3675ae74f44 | 51910bcd4213563e002c1b2622d6035b |

Add the MD5 of the float32 models with `md5sum models/*/*_float32.h5 >> models/checksums.md5` (macOS: `md5`).
