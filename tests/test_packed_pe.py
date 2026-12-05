"""Parallel pe with two products per DSP (ConvWriter.write_parallel_pe, can_pack).

With weights of up to 5 bits, a full Conv pe with an even P computes two output channels in one DSP: the
shared activation times w1 * 2^22 + w0, the window word's products summed in the DSP cascade, then the
two fields split by rounding. The outputs must be bit-identical to today's chain (line buffer -> pe, one
value per cycle) on two images, with 4-bit weights that often saturate at -8 and 7 and 8-bit activations
down to -128. An odd P, a depthwise Conv and 8-bit weights keep one product per multiplier.
On the MobileNetV2 ImageNet pe_Conv_3 (128 products per cycle) HLS estimates 3950 LUT and 64 DSP instead
of 11732 LUT and 0 DSP, at the same latency.

Run: python tests/test_packed_pe.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import test_parallel_pe as tp
from test_exact_add_concat_gemm import quant, save

VITIS_INCLUDE = tp.VITIS_INCLUDE


def build(path, ci, co, h, k, pad, stride, group, wbits=4):
    rng = np.random.default_rng(0)
    ho = (h + 2 * pad - k) // stride + 1
    wq = helper.make_node("Quant", ["w0", "s_w", "zero", "wbits"], ["Quant_1_out0"], name="Quant_1",
                          domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")
    nodes = [quant("x", "xq", "s_in", "Quant_0"), wq,
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["o"], kernel_shape=[k, k], pads=[pad] * 4,
                              strides=[stride] * 2, group=group, dilations=[1, 1], name="Conv_0")]
    save(nodes, [("w0", rng.uniform(-1, 1, (co, ci // group, k, k))), ("wbits", float(wbits)),
                 ("b0", np.round(rng.uniform(-1, 1, co) * 64) / 64)],
         ("x", [1, ci, h, h]), ("o", [1, co, ho, ho]),
         {"xq": [1, ci, h, h], "Quant_1_out0": [co, ci // group, k, k]}, path)


# (Ci, Co, size, kernel, pad, stride, group), [(S, P, packed), ...]
CASES = [((6, 4, 6, 3, 1, 1, 1), [(2, 2, True), (3, 4, True), (6, 4, True), (6, 1, False)]),
         ((16, 8, 4, 1, 0, 1, 1), [(8, 8, True), (16, 2, True)]),
         ((6, 6, 5, 3, 1, 2, 6), [(3, 3, False), (6, 6, False)])]                # depthwise


def test_packed_pe():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(2)
    original = tp.build
    tp.build = build
    try:
        for case, widths in CASES:
            ci, co, h, k = case[:4]
            dw = case[6] > 1
            with tempfile.TemporaryDirectory() as tmp:
                writer, out = tp.generate(tmp, case)
                d1 = os.path.join(out, "Cpp", "Conv_0")
                assert "ap_fixed< 4," in open(os.path.join(d1, "my_types_Conv_0.h")).read(), "weights not 4-bit"
                act = tp.streams(d1, "line_buffer_Conv_0", "line_buffer_Conv_0.h")[0]
                values = (np.round(rng.uniform(-8, 7.99, (h, h, ci)) * 16) / 16).reshape(-1)
                values[:ci * 3] = -8.0                                      # -128 activations
                ref = tp.run(d1, values, act, None, 1)
                assert all(left == 0 for _, left in ref) and len(ref[0][0]) > 0, case
                for s, p, packed in widths:
                    d = os.path.join(tmp, f"s{s}_p{p}")
                    cal = os.path.join(tmp, f"cal_s{s}_p{p}")
                    shutil.copytree(d1, d)
                    shutil.copytree(os.path.join(out, "CAL"), cal)
                    writer.write_parallel_line_buffer(cal, d, s, 1 if dw else co // p)
                    writer.write_parallel_pe(cal, d, s, p)
                    src = open(os.path.join(d, "pe_Conv_0.cpp")).read()
                    assert ("ap_int<48> pk" in src) == packed, (case, s, p, packed)
                    got = tp.run(d, values, act, s, p)
                    assert got == ref, (case, s, p, got[0][0][:6], ref[0][0][:6])
    finally:
        tp.build = original


def test_can_pack_limits():
    from writers.ConvWriter import can_pack
    types = """    typedef ap_fixed< 8, 4, AP_RND_CONV, AP_SAT>  ACT_a;
    typedef ap_ufixed< 8, 4, AP_RND_CONV, AP_SAT>  ACT_u;
    typedef ap_fixed< 4, 0, AP_RND_CONV, AP_SAT>  COEFF_c;
    typedef ap_fixed< 8, 0, AP_RND_CONV, AP_SAT>  COEFF_8;
    typedef ap_fixed< 14, 6>  ACT_mac;
"""
    assert can_pack(types, "ACT_a", "COEFF_c", 1024)               # 2^10 products of at most 2^10
    assert not can_pack(types, "ACT_a", "COEFF_c", 1025)           # could reach 2^21: field overflow
    assert can_pack(types, "ACT_u", "COEFF_c", 512) and not can_pack(types, "ACT_u", "COEFF_c", 513)
    assert not can_pack(types, "ACT_a", "COEFF_8", 2)              # 8-bit weights do not fit 27 - 22 bits
    assert not can_pack(types.replace("< 14, 6>", "< 14, 6, AP_TRN, AP_SAT>"), "ACT_a", "COEFF_c", 2)
    assert not can_pack(types.replace("< 14, 6>", "< 12, 6>"), "ACT_a", "COEFF_c", 2)   # 6 < 4 + 4 fraction bits


if __name__ == "__main__":
    test_can_pack_limits()
    test_packed_pe()
    print("PASS")
