"""XDF sources: a Conv writes its output from its pe actor, also into the line buffer of the next layer.

Issue W14: when a Conv fed a Conv or a MaxPool directly (no Relu or BN in between), the XDF connected the
next line buffer to "Conv_N", an instance that does not exist, instead of "pe_Conv_N".
Model: x -> Quant -> Conv_0 3x3 -> Conv_1 3x3 -> MaxPool_0 2x2 stride 2.

Run: python tests/test_xdf_sources.py
"""
import os
import re
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_exact_add_concat_gemm import quant, save


def test_conv_feeds_line_buffer():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    rng = np.random.default_rng(0)
    conv = lambda x, w, b, y, name: helper.make_node("Conv", [x, w, b], [y], name=name, kernel_shape=[3, 3],
                                                    pads=[1] * 4, strides=[1, 1], group=1, dilations=[1, 1])
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "q0", "s_w", "Quant_1"), quant("w1", "q1", "s_w", "Quant_2"),
             conv("xq", "q0", "b0", "c0", "Conv_0"), conv("c0", "q1", "b1", "c1", "Conv_1"),
             helper.make_node("MaxPool", ["c1"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.onnx")
        save(nodes, [("w0", rng.uniform(-1, 1, (4, 2, 3, 3))), ("b0", np.zeros(4)),
                     ("w1", rng.uniform(-1, 1, (4, 4, 3, 3))), ("b1", np.zeros(4))],
             ("x", [1, 2, 4, 4]), ("o", [1, 4, 2, 2]),
             {"xq": [1, 2, 4, 4], "c0": [1, 4, 4, 4], "c1": [1, 4, 4, 4], "q0": [4, 2, 3, 3], "q1": [4, 4, 3, 3]}, path)
        out = os.path.join(tmp, "out")
        backend(out, frontend(path, out))
        xdf = open(os.path.join(out, "example_output", "CAL", "XDF_file.xdf")).read()
    instances = set(re.findall(r'<Instance id="([^"]+)"', xdf))
    sources = dict((d, s) for d, s in re.findall(r'<Connection dst="([^"]*)" dst-port="input_0" src="([^"]*)"', xdf))
    assert sources["line_buffer_Conv_1"] == "pe_Conv_0", sources
    assert sources["line_buffer_mp_0"] == "pe_Conv_1", sources
    assert all(s in instances for s in re.findall(r'src="([^"]+)"', xdf)), "a connection from a missing instance"


if __name__ == "__main__":
    test_conv_feeds_line_buffer()
    print("PASS")
