"""Backend of the parallel design (backend(..., parallel=...), step 3g).

The whole network is simulated with qonnx2mdc.verify (actors wired from the XDF, raw bits between actors,
two images in a row). The parallel design must print the same output bits as today's design and leave no
word on any stream, at S = 1 and P = 1 everywhere, at the (S, P) of the chooser for a high frame rate,
and at hand-picked mixed widths, where width converters are needed. Also checked: the (S, P) in the json,
the converters in the XDF and TCL, a 1x1 Conv with P = Co without line buffer, the skip FIFO depth of a
residual Add in words, and today's design unchanged when `parallel` is not given.

Models (synthetic):
  pool: x -> Conv_0 3x3 -> BatchNormalization_0 -> Relu_0 -> MaxPool_0 2x2 stride 2 -> Conv_1 3x3 -> Gemm_0
        -> Sigmoid_0
  residual: x -> Conv_0 3x3 -> Relu_0 -> Conv_1 depthwise 3x3 stride 2 -> Conv_2 1x1 -> Add_0(Conv_1, Conv_2)
        -> Concat_0(Conv_1, Add_0) -> GlobalAveragePool_0 -> Gemm_0

Run: python tests/test_parallel_backend.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import json
import os
import re
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qonnx2mdc.verify import VITIS_INCLUDE, simulate
from test_exact_add_concat_gemm import quant, save



def build_pool(path):
    rng = np.random.default_rng(6)
    conv = lambda x, w, b, y, name: helper.make_node("Conv", [x, w, b], [y], name=name, dilations=[1, 1],
                                                    kernel_shape=[3, 3], pads=[1] * 4, strides=[1, 1], group=1)
    nodes = [quant("x", "xq", "s_in", "Quant_0"),
             quant("w0", "q0", "s_w", "Quant_1"), quant("w1", "q1", "s_w", "Quant_2"), quant("w2", "q2", "s_w", "Quant_3"),
             conv("xq", "q0", "b0", "c0", "Conv_0"),
             helper.make_node("BatchNormalization", ["c0", "g", "be", "mu", "var"], ["bn"], name="BatchNormalization_0"),
             helper.make_node("Relu", ["bn"], ["r0"], name="Relu_0"),
             helper.make_node("MaxPool", ["r0"], ["m0"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
             conv("m0", "q1", "b1", "c1", "Conv_1"),
             helper.make_node("Flatten", ["c1"], ["f"], axis=1, name="Flatten_0"),
             helper.make_node("MatMul", ["f", "q2"], ["mm"], name="MatMul_0"),
             helper.make_node("Add", ["mm", "b2"], ["l"], name="Add_0"),
             helper.make_node("Sigmoid", ["l"], ["o"], name="Sigmoid_0")]
    bias = lambda n: np.round(rng.uniform(-1, 1, n) * 64) / 64
    save(nodes, [("w0", rng.uniform(-1, 1, (8, 2, 3, 3))), ("b0", bias(8)), ("g", rng.uniform(0.5, 2, 8)),
                 ("be", rng.uniform(-1, 1, 8)), ("mu", rng.uniform(-1, 1, 8)), ("var", rng.uniform(0.5, 2, 8)),
                 ("w1", rng.uniform(-1, 1, (8, 8, 3, 3))), ("b1", bias(8)), ("w2", rng.uniform(-0.2, 0.2, (128, 10))),
                 ("b2", bias(10))],
         ("x", [1, 2, 8, 8]), ("o", [1, 10]),
         {"xq": [1, 2, 8, 8], "c0": [1, 8, 8, 8], "bn": [1, 8, 8, 8], "r0": [1, 8, 8, 8], "m0": [1, 8, 4, 4],
          "c1": [1, 8, 4, 4], "f": [1, 128], "mm": [1, 10], "l": [1, 10],
          "q0": [8, 2, 3, 3], "q1": [8, 8, 3, 3], "q2": [128, 10]}, path)


def build_residual(path):
    rng = np.random.default_rng(5)
    conv = lambda x, w, b, y, name, **a: helper.make_node("Conv", [x, w, b], [y], name=name, dilations=[1, 1], **a)
    nodes = [quant("x", "xq", "s_in", "Quant_0"),
             quant("w0", "q0", "s_w", "Quant_1"), quant("w1", "q1", "s_w", "Quant_2"),
             quant("w2", "q2", "s_w", "Quant_3"), quant("w3", "q3", "s_w", "Quant_4"),
             conv("xq", "q0", "b0", "c0", "Conv_0", kernel_shape=[3, 3], pads=[1] * 4, strides=[1, 1], group=1),
             helper.make_node("Relu", ["c0"], ["r0"], name="Relu_0"),
             conv("r0", "q1", "b1", "c1", "Conv_1", kernel_shape=[3, 3], pads=[1] * 4, strides=[2, 2], group=8),
             conv("c1", "q2", "b2", "c2", "Conv_2", kernel_shape=[1, 1], pads=[0] * 4, strides=[1, 1], group=1),
             helper.make_node("Add", ["c1", "c2"], ["a0"], name="Add_0"),
             helper.make_node("Concat", ["c1", "a0"], ["cat"], axis=1, name="Concat_0"),
             helper.make_node("GlobalAveragePool", ["cat"], ["g"], name="GlobalAveragePool_0"),
             helper.make_node("Flatten", ["g"], ["f"], axis=1, name="Flatten_0"),
             helper.make_node("MatMul", ["f", "q3"], ["mm"], name="MatMul_0"),
             helper.make_node("Add", ["mm", "b3"], ["o"], name="Add_1")]
    bias = lambda n: np.round(rng.uniform(-1, 1, n) * 64) / 64
    save(nodes, [("w0", rng.uniform(-1, 1, (8, 4, 3, 3))), ("b0", bias(8)), ("w1", rng.uniform(-1, 1, (8, 1, 3, 3))),
                 ("b1", bias(8)), ("w2", rng.uniform(-1, 1, (8, 8, 1, 1))), ("b2", bias(8)),
                 ("w3", rng.uniform(-1, 1, (16, 6))), ("b3", bias(6))],
         ("x", [1, 4, 6, 6]), ("o", [1, 6]),
         {"xq": [1, 4, 6, 6], "c0": [1, 8, 6, 6], "r0": [1, 8, 6, 6], "c1": [1, 8, 3, 3], "c2": [1, 8, 3, 3],
          "a0": [1, 8, 3, 3], "cat": [1, 16, 3, 3], "g": [1, 16, 1, 1], "f": [1, 16], "mm": [1, 6],
          "q0": [8, 4, 3, 3], "q1": [8, 1, 3, 3], "q2": [8, 8, 1, 1], "q3": [16, 6]}, path)


def design(tmp, model_path, tag, **kw):
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    out = os.path.join(tmp, tag)
    backend(out, frontend(model_path, out), **kw)
    return os.path.join(out, "example_output")


def check(tmp, model_path, values, variants):
    """Today's design and each parallel variant: same output bits, nothing left. Returns the folders."""
    ref_dir = design(tmp, model_path, "today")
    ref, left = simulate(ref_dir, values, 2, os.path.join(tmp, "build_today"))
    assert left == 0 and len(ref[0]) > 0 and ref[0] == ref[1], (left, ref)
    assert "convert_" not in open(os.path.join(ref_dir, "CAL", "XDF_file.xdf")).read()
    dirs = {}
    for tag, kw in variants.items():
        d = design(tmp, model_path, tag, **kw)
        got, left = simulate(d, values, 2, os.path.join(tmp, "build_" + tag))
        assert got == ref and left == 0, (tag, left, got[0][:4], ref[0][:4])
        dirs[tag] = d
    return dirs


def converters(d):
    return re.findall(r'<Instance id="(convert_\w+)"', open(os.path.join(d, "CAL", "XDF_file.xdf")).read())


def test_pool_model():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    mixed = {"Conv_0": (1, 4), "BatchNormalization_0": (2, 0), "Relu_0": (8, 0), "MaxPool_0": (4, 0),
             "Conv_1": (2, 8), "Gemm_0": (8, 5)}
    values = np.round(np.random.default_rng(0).uniform(-8, 7.9, 128) * 16) / 16
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_pool(model_path)
        dirs = check(tmp, model_path, values, {"s1": dict(parallel={}), "fast": dict(parallel=True, target_fps=1e7),
                                               "mixed": dict(parallel=mixed)})
        sizes = json.load(open(os.path.join(dirs["mixed"], "json.json")))
        assert sizes["Conv_1"]["PARALLEL"] == [2, 8] and sizes["Sigmoid_0"]["PARALLEL"] == [1, 1]
        # pe_Conv_0 (4) -> BN (2) -> Relu (8) -> MaxPool (4) -> Conv_1 (2); Gemm (5) -> Sigmoid (1)
        assert len(converters(dirs["mixed"])) == 5, converters(dirs["mixed"])
        tcl = open(os.path.join(dirs["mixed"], "Cpp", "TCL_file.tcl")).read()
        cal = os.listdir(os.path.join(dirs["mixed"], "CAL"))
        for c in converters(dirs["mixed"]):
            assert f"set_top {c}" in tcl and c + ".cal" in cal, c
        # the fast design uses wide words: the chooser keeps every word within AP_INT_MAX_W
        fast = json.load(open(os.path.join(dirs["fast"], "json.json")))
        assert max(v["PARALLEL"][0] for v in fast.values() if "PARALLEL" in v) > 1


def test_residual_model():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    mixed = {"Conv_0": (2, 4), "Relu_0": (4, 0), "Conv_1": (4, 4), "Conv_2": (2, 8), "Add_0": (4, 0),
             "Concat_0": (8, 0), "GlobalAveragePool_0": (16, 0), "Gemm_0": (16, 3)}
    values = (np.round(np.random.default_rng(1).uniform(-8, 7.9, 144) * 16) / 16)
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_residual(model_path)
        dirs = check(tmp, model_path, values, {"s1": dict(parallel={}), "mixed": dict(parallel=mixed),
                                               "fast": dict(parallel=True, target_fps=1e7)})
        xdf = open(os.path.join(dirs["mixed"], "CAL", "XDF_file.xdf")).read()
        # Conv_2 is 1x1 stride 1 with P = Co: its pe reads Conv_1's words directly
        assert 'Instance id="line_buffer_Conv_2"' not in xdf and 'Instance id="line_buffer_Conv_1"' in xdf
        assert "line_buffer_Conv_2" not in open(os.path.join(dirs["mixed"], "Cpp", "TCL_file.tcl")).read()
        assert re.search(r'dst="Add_0"[^>]*>\s*<Attribute kind="Value" name="bufferSize"', xdf)
        # the network input carries the S = 2 values Conv_0 reads per word, without a width converter: one value
        # per word made the input port the slowest stage of the 224x224 test design (150 528 cycles per image)
        port = lambda x: int(re.search(r'<Port kind="Input".*?value="(\d+)"', x, re.S).group(1))
        today = open(os.path.join(tmp, "today", "example_output", "CAL", "XDF_file.xdf")).read()
        assert port(xdf) == 2 * port(today), (port(xdf), port(today))
        assert not [c for c in converters(dirs["mixed"]) if c.startswith("convert_input")], converters(dirs["mixed"])


def test_skip_fifo_in_words():
    """The skip FIFO depth of a residual Add, in words of the S of that Add, a power of two, at least 64."""
    from qonnx2mdc.perf_model import skip_fifo_words
    depths = {("Add_0", "t"): 4096, ("Add_1", "u"): 100}
    for s, words in [(1, 4096), (2, 2048), (3, 2048), (8, 512), (128, 64)]:
        assert skip_fifo_words(depths, {"Add_0": s}) == {("Add_0", "t"): words, ("Add_1", "u"): 128}, s


if __name__ == "__main__":
    test_pool_model()
    test_residual_model()
    test_skip_fifo_in_words()
    print("PASS")
