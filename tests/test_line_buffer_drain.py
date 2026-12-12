"""The line buffers of today's (folded) design read the whole input image.

When the last window ends before the image does (a 2x2 stride-2 MaxPool on 5 rows, a 3x3 stride-2 Conv
without padding on 6 rows), the line buffer stopped at the last window and left the rest of the image on its
input stream; the next image then started with those words. Found on a 7x7 MaxPool of an MNIST model (256
words left per image). Each line buffer now reads the unused rows and columns after its last window.

Check: two different images in one run give the same output words as each image alone, and no word is left
on any stream.

Run: python tests/test_line_buffer_drain.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qonnx2mdc.verify import VITIS_INCLUDE, simulate
from test_exact_add_concat_gemm import quant, save
from test_parallel_backend import design


def build_maxpool(path):
    nodes = [quant("x", "xq", "s_in", "Quant_0"),
             helper.make_node("MaxPool", ["xq"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    save(nodes, [], ("x", [1, 2, 5, 5]), ("o", [1, 2, 2, 2]), {"xq": [1, 2, 5, 5]}, path)


def build_conv(path):
    rng = np.random.default_rng(1)
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "q0", "s_w", "Quant_1"),
             helper.make_node("Conv", ["xq", "q0", "b0"], ["o"], kernel_shape=[3, 3], pads=[0, 0, 0, 0],
                              strides=[2, 2], group=1, dilations=[1, 1], name="Conv_0")]
    save(nodes, [("w0", rng.uniform(-1, 1, (2, 2, 3, 3))), ("b0", np.zeros(2))], ("x", [1, 2, 6, 6]),
         ("o", [1, 2, 2, 2]), {"xq": [1, 2, 6, 6], "q0": [2, 2, 3, 3]}, path)


def check(build, n_values):
    rng = np.random.default_rng(2)
    images = np.round(rng.uniform(-4, 4, (2, n_values)) * 16) / 16
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.onnx")
        build(path)
        d = design(tmp, path, "today")
        both, left = simulate(d, images, 0, os.path.join(tmp, "b2"))
        assert left == 0, f"{left} words left on the streams"
        for i in range(2):
            alone, _ = simulate(d, images[i], 1, os.path.join(tmp, f"b{i}"))
            assert both[i] == alone[0], (i, both[i], alone[0])
        assert both[0] != both[1]


def test_maxpool_reads_the_rows_after_the_last_window():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    check(build_maxpool, 2 * 5 * 5)


def test_conv_reads_the_rows_after_the_last_window():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    check(build_conv, 2 * 6 * 6)


if __name__ == "__main__":
    test_maxpool_reads_the_rows_after_the_last_window()
    test_conv_reads_the_rows_after_the_last_window()
    print("done")
