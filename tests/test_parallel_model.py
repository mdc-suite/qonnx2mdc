"""Cycle model of the planned parallel design (perf_model: par_widths, choose_parallel, parallel_cycles).

S values of one pixel per stream word, P output channels per cycle, a whole K*K*S window word per cycle
from the line buffer, replayed Co/P times. Counts checked by hand on a pointwise Conv, a Relu and a
depthwise 3x3 stride 2 Conv; the (S, P) chosen for a period; width converters where the widths differ;
and --clock-mhz reaching the HLS clock and the report.

Run: python tests/test_parallel_model.py
"""
import os
import sys
import tempfile

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qonnx2mdc.perf_model import choose_parallel, par_widths, parallel_cycles


def pw_dw():
    """x (8 ch, 8x8) -> Conv_0 1x1 8->16 -> Relu_0 -> Conv_1 depthwise 3x3 stride 2 pad 1 -> (16 ch, 4x4)."""
    vi = lambda n, c, hw: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, hw, hw])
    w0 = numpy_helper.from_array(np.zeros((16, 8, 1, 1), np.float32), "w0")
    w1 = numpy_helper.from_array(np.zeros((16, 1, 3, 3), np.float32), "w1")
    nodes = [helper.make_node("Conv", ["x", "w0"], ["c"], "Conv_0", kernel_shape=[1, 1]),
             helper.make_node("Relu", ["c"], ["r"], "Relu_0"),
             helper.make_node("Conv", ["r", "w1"], ["o"], "Conv_1", kernel_shape=[3, 3], group=16,
                              pads=[1, 1, 1, 1], strides=[2, 2])]
    g = helper.make_graph(nodes, "g", [vi("x", 8, 8)], [vi("o", 16, 4)], [w0, w1],
                          value_info=[vi("c", 16, 8), vi("r", 16, 8)])
    return ModelWrapper(helper.make_model(g))


def test_counts():
    m = pw_dw()
    rows = {r["actor"]: r for r in parallel_cycles(m, {"Conv_0": (2, 4), "Relu_0": (4, 0), "Conv_1": (4, 4)})}
    cycles = {a: r["cycles"] for a, r in rows.items()}
    # Conv_0: 64 pixels, 16/4 = 4 groups x 8/2 = 4 words = 16 window words per pixel;
    # its line buffer also reads 64 positions of 8/2 words
    # Relu_0: 16 x 64 values / 4. Conv_1: 100 padded positions x 16/4 words, 16 pixels x 4 window words
    # (no overhead per pixel in the line buffer or the pe: cosim, steps 3d and 3e; the line buffer reads and
    # sends in the same cycle, so it takes the larger of the two counts)
    assert cycles == {"line_buffer_Conv_0": max(64 * 4, 64 * 16),
                      "weight_Conv_0": 64 * 16,
                      "bias_Conv_0": 64 * 4,
                      "pe_Conv_0": 64 * 16,
                      "Relu_0": 16 * 64 // 4,
                      "line_buffer_Conv_1": max(100 * 4, 16 * 4),
                      "weight_Conv_1": 16 * 4,
                      "bias_Conv_1": 16 * 4,
                      "pe_Conv_1": 16 * 4}, cycles
    assert rows["pe_Conv_0"]["mults"] == 1 * 1 * 2 * 4 and rows["pe_Conv_0"]["macs"] == 64 * 8 * 16
    assert rows["pe_Conv_1"]["mults"] == 3 * 3 * 4 and rows["pe_Conv_1"]["macs"] == 16 * 9 * 16

    # Relu_0 at 2 values per word: Conv_0 writes 4-wide words and Conv_1 reads 4-wide ones, two converters
    conv = {r["actor"]: r["cycles"] for r in parallel_cycles(m, {"Conv_0": (2, 4), "Relu_0": (2, 0), "Conv_1": (4, 4)})
            if r["actor"].startswith("convert_")}
    assert conv == {"convert_c_Relu_0": 1024 // 2, "convert_r_Conv_1": 1024 // 2}, conv

    # P = Co: no replay, so the 1x1 stride 1 Conv needs no line buffer
    assert "line_buffer_Conv_0" not in {r["actor"] for r in parallel_cycles(m, {"Conv_0": (2, 16)})}

    assert (3, 1) not in par_widths(m, m.graph.node[0])                  # S must divide the 8 input channels
    assert par_widths(m, m.graph.node[2])[-1] == (16, 16)                 # depthwise: P = S


def test_grouped():
    """Conv 3x3 pad 1, 8 -> 8 channels, group 2, on 4x4: the pe computes the two groups one after the other."""
    vi = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 8, 4, 4])
    w = numpy_helper.from_array(np.zeros((8, 4, 3, 3), np.float32), "w")
    node = helper.make_node("Conv", ["x", "w"], ["o"], "Conv_0", kernel_shape=[3, 3], group=2, pads=[1, 1, 1, 1])
    m = ModelWrapper(helper.make_model(helper.make_graph([node], "g", [vi("x")], [vi("o")], [w])))
    assert par_widths(m, node)[-1] == (4, 4)                              # 4 channels per group
    rows = {r["actor"]: r for r in parallel_cycles(m, {"Conv_0": (2, 2)})}
    # 8/2 = 4 output groups of P, each 4/2 = 2 words of its own input group: 8 words per pixel
    assert {a: r["cycles"] for a, r in rows.items()} == {"line_buffer_Conv_0": max(36 * 4, 16 * 8),
                                                         "weight_Conv_0": 16 * 8, "bias_Conv_0": 16 * 4,
                                                         "pe_Conv_0": 16 * 8}
    assert rows["pe_Conv_0"]["macs"] == 16 * 9 * 4 * 8 and rows["pe_Conv_0"]["mults"] == 9 * 2 * 2


def test_choose():
    m = pw_dw()
    # period 300: Conv_0 needs 64 * (16/P)*(8/S) <= 300, so (16/P)*(8/S) <= 4, at S * P = 32 products:
    # (2, 16) without replay and line buffer comes first; Relu_0 needs S >= 1024/300, the divisor 4;
    # Conv_1 needs max(100*16/S, 16*16/S) <= 300, S = 8
    assert choose_parallel(m, 300) == {"Conv_0": (2, 16), "Relu_0": (4, 0), "Conv_1": (8, 8)}
    # a period nobody reaches: every node takes its fastest widths
    assert choose_parallel(m, 10) == {"Conv_0": (8, 16), "Relu_0": (16, 0), "Conv_1": (16, 16)}
    assert max(r["cycles"] for r in parallel_cycles(m, choose_parallel(m, 300))) <= 300


def test_word_limit():
    """With the bit widths, no chosen word is wider than MAX_WORD_BITS (AP_INT_MAX_W), even when the period
    asks for the widest (S, P)."""
    from qonnx2mdc.perf_model import MAX_WORD_BITS, _word_bits
    m = pw_dw()
    bits = {"Conv_0": (64, 32), "Relu_0": (32, 0), "Conv_1": (64, 32)}
    # without the bits: the fastest widths, Conv_1 at S = 16 has a 9 * 16 * 64 = 9216-bit window
    assert choose_parallel(m, 10)["Conv_1"] == (16, 16)
    choice = choose_parallel(m, 10, bits)
    for node in m.graph.node:
        s, p = choice[node.name]
        assert _word_bits(m, node, s, p, bits[node.name]) <= MAX_WORD_BITS, (node.name, s, p)
    # the window of the depthwise Conv_1: 9 * S * 64 bits, so S = 4 at most; its weight word 9 * S * 32
    assert choice["Conv_1"] == (4, 4) and _word_bits(m, m.graph.node[2], 4, 4, (64, 32)) == 9 * 4 * 64
    # Conv_0 1x1 at (8, 16): 128 coefficients of 32 bits, exactly 4096, so it stays
    assert choice["Conv_0"] == (8, 16)


def test_clock_mhz():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    from test_backend_checks import save_conv_then

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.onnx")
        save_conv_then(path, "Relu")
        out = os.path.join(tmp, "out")
        backend(out, frontend(path, out), clock_mhz=200)
        tcl = [f for f in os.listdir(os.path.join(out, "example_output", "Cpp")) if f.endswith(".tcl")]
        text = open(os.path.join(out, "example_output", "Cpp", tcl[0])).read()
        assert "create_clock -period 5 " in text, text[-400:]
        report = open(os.path.join(out, "example_output", "perf_report.txt")).read()
        assert "parallel design" in report and "at 200 MHz" in report, report


if __name__ == "__main__":
    test_counts()
    test_grouped()
    test_choose()
    test_word_limit()
    test_clock_mhz()
    print("PASS")
