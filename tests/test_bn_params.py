"""BatchNorm parameters are put on the 2^-16 grid of the 32-bit coefficient type.

The conversion used an int32 cast, so a folded scale or shift of 2^15 or more wrapped around
to a negative number (40000 became -32768). It now saturates like ap_fixed with AP_SAT.

Run: python tests/test_bn_params.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_float_to_fixed_saturates():
    from qonnx2mdc.writers.BatchNormalizationWriter import float_to_fixed

    out = float_to_fixed(np.array([40000.0, -40000.0, 1.5, 2.0 ** -17 * 3]))
    assert out[0] == 2.0 ** 15 - 2.0 ** -16, out[0]          # largest ap_fixed<32,16>
    assert out[1] == -2.0 ** 15, out[1]
    assert out[2] == 1.5
    assert out[3] == 2.0 ** -16 * 2, out[3]                  # 1.5 steps: half to even


if __name__ == "__main__":
    test_float_to_fixed_saturates()
    print("PASS")
