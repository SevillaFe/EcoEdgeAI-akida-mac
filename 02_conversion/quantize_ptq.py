#!/usr/bin/env python3
"""
4-bit post-training quantization (Akida v1 "8/4/4" scheme) with cnn2snn.

  python quantize_ptq.py --fp32_h5 models/pilotnet/pilotnet_float32.h5 \
                         --out_h5  models/pilotnet/pilotnet_q4_cnn2snn.h5

Same call as used for the paper: 8-bit weights in the input layer, 4-bit weights
and activations elsewhere. The quantized Keras model can be executed in TensorFlow
(software simulation of the quantized arithmetic) and is the input of convert_fixed.py.
No QAT is applied (see CHANGELOG.md).
"""
import argparse
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from keras import models as keras_models
from cnn2snn import quantize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32_h5", required=True)
    ap.add_argument("--out_h5", required=True)
    ap.add_argument("--bits", type=int, default=4)
    a = ap.parse_args()
    model = keras_models.load_model(a.fp32_h5, compile=False)
    q = quantize(model, input_weight_quantization=8, weight_quantization=a.bits, activ_quantization=a.bits)
    q.save(a.out_h5)
    print("saved", a.out_h5)


if __name__ == "__main__":
    main()
