"""Parallel pe with two products per DSP (ConvWriter.write_parallel_pe, can_pack).

With weights of up to 5 bits, a full Conv pe with an even P computes two output channels in one DSP: the
shared activation times w1 * 2^22 + w0, the window word's products summed in the DSP cascade, then the
two fields split by rounding. The outputs must be bit-identical to today's chain (line buffer -> pe, one
value per cycle) on two images, with 4-bit weights that often saturate at -8 and 7 and 8-bit activations
down to -128. An odd P and a depthwise Conv keep one product per multiplier. With 8-bit weights the
shift is 18 and the products of a window word are summed in chunks of 7 (one DSP cascade each, split, added
in fabric): test_packed_pe_8bit checks those outputs against the chain with weights at -128 and 127.
On pe_Conv_3 of a 224x224 depthwise-separable design (128 products per cycle) HLS estimates 3950 LUT and 64 DSP instead
of 11732 LUT and 0 DSP, at the same latency.

Run: python tests/test_packed_pe.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import functools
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


def build(path, ci, co, h, k, pad, stride, group, wbits=4, extremes=False):
    rng = np.random.default_rng(0)
    w = rng.uniform(-1, 1, (co, ci // group, k, k))
    if extremes:            # integer weights -128 and 127 (scale 2^-6): the largest products of a chunk
        w = np.where(rng.random(w.shape) < 0.7, -2.0, 127 / 64)
        w[:2] = -2.0        # channels 0 and 1 (one DSP pair) all -128
    ho = (h + 2 * pad - k) // stride + 1
    wq = helper.make_node("Quant", ["w0", "s_w", "zero", "wbits"], ["Quant_1_out0"], name="Quant_1",
                          domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")
    nodes = [quant("x", "xq", "s_in", "Quant_0"), wq,
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["o"], kernel_shape=[k, k], pads=[pad] * 4,
                              strides=[stride] * 2, group=group, dilations=[1, 1], name="Conv_0")]
    save(nodes, [("w0", w), ("wbits", float(wbits)),
                 ("b0", np.round(rng.uniform(-1, 1, co) * 64) / 64)],
         ("x", [1, ci, h, h]), ("o", [1, co, ho, ho]),
         {"xq": [1, ci, h, h], "Quant_1_out0": [co, ci // group, k, k]}, path)


# (Ci, Co, size, kernel, pad, stride, group), [(S, P, packed), ...]
CASES = [((6, 4, 6, 3, 1, 1, 1), [(2, 2, True), (3, 4, True), (6, 4, True), (6, 1, False)]),
         ((16, 8, 4, 1, 0, 1, 1), [(8, 8, True), (16, 2, True)]),
         ((6, 6, 5, 3, 1, 2, 6), [(3, 3, False), (6, 6, False)])]                # depthwise


# 8-bit weights: chunks of 7 products (m = 18, 54, 16, 8 are all chunked)
CASES8 = [((6, 4, 6, 3, 1, 1, 1), [(2, 2, True), (6, 4, True), (6, 1, False)]),
          ((16, 8, 4, 1, 0, 1, 1), [(8, 8, True), (16, 2, True)])]


def test_packed_pe(cases=CASES, wbits=4, extremes=False):
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(2)
    original = tp.build
    tp.build = functools.partial(build, wbits=wbits, extremes=extremes)
    try:
        for case, widths in cases:
            ci, co, h, k = case[:4]
            dw = case[6] > 1
            with tempfile.TemporaryDirectory() as tmp:
                writer, out = tp.generate(tmp, case)
                d1 = os.path.join(out, "Cpp", "Conv_0")
                types = open(os.path.join(d1, "my_types_Conv_0.h")).read()
                assert f"ap_fixed< {wbits}," in types, f"weights not {wbits}-bit"
                act = tp.streams(d1, "line_buffer_Conv_0", "line_buffer_Conv_0.h")[0]
                values = (np.round(rng.uniform(-8, 7.99, (h, h, ci)) * 16) / 16).reshape(-1)
                values[:ci * 3] = -8.0                                      # -128 activations
                if extremes:    # first 3 rows -128: whole windows of products 2^14 in the -128 channel pair
                    values[:3 * h * ci] = -8.0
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
                    m = case[3] ** 2 * s
                    assert ("ch += 7" in src) == (packed and wbits == 8), (case, s, p)
                    got = tp.run(d, values, act, s, p)
                    assert got == ref, (case, s, p, got[0][0][:6], ref[0][0][:6])
    finally:
        tp.build = original


def test_can_pack_limits():
    from qonnx2mdc.writers.ConvWriter import can_pack
    types = """    typedef ap_fixed< 8, 4, AP_RND_CONV, AP_SAT>  ACT_a;
    typedef ap_ufixed< 8, 4, AP_RND_CONV, AP_SAT>  ACT_u;
    typedef ap_fixed< 4, 0, AP_RND_CONV, AP_SAT>  COEFF_c;
    typedef ap_fixed< 8, 0, AP_RND_CONV, AP_SAT>  COEFF_8;
    typedef ap_fixed< 14, 6>  ACT_mac;
"""
    assert can_pack(types, "ACT_a", "COEFF_c", 1024) == (22, 1024)  # products of at most 2^10: one cascade
    assert can_pack(types, "ACT_a", "COEFF_c", 4096) == (22, 2047)  # 2047 x 2^10 < 2^21: chunks of 2047
    assert can_pack(types, "ACT_u", "COEFF_c", 4096) == (22, 1023)
    assert can_pack(types, "ACT_a", "COEFF_8", 54) is None          # 6 fraction bits < 4 + 8: products not exact
    t8 = types.replace("< 14, 6>", "< 28, 12>")
    assert can_pack(t8, "ACT_a", "COEFF_8", 54) == (18, 7)          # 8-bit weights: 26 - 8 bits, 7 x 2^14 < 2^17
    assert can_pack(t8, "ACT_u", "COEFF_8", 54) == (18, 3)          # unsigned activations: products up to 2^15
    assert not can_pack(types.replace("< 14, 6>", "< 14, 6, AP_TRN, AP_SAT>"), "ACT_a", "COEFF_c", 2)
    assert not can_pack(types.replace("< 14, 6>", "< 12, 6>"), "ACT_a", "COEFF_c", 2)   # 6 < 4 + 4 fraction bits


def test_packed_pe_8bit():
    test_packed_pe(CASES8, wbits=8, extremes=True)


if __name__ == "__main__":
    test_can_pack_limits()
    test_packed_pe()
    test_packed_pe_8bit()
    print("PASS")
