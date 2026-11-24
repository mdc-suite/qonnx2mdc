"""Conv without bias: qonnx2mdc must generate it and the C++ must match ONNX Runtime.

PyTorch and Brevitas export a Conv followed by BatchNorm with bias=False, so the
ONNX Conv node has only two inputs (x, W). The generated bias actor then streams zeros.

Run: python tests/test_conv_no_bias.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")
TOLERANCE = 1e-2

HARNESS = r"""
#include <hls_stream.h>
#include <ap_fixed.h>
#include <cstdio>
#include "my_sizes.h"
#include "my_types.h"
using namespace hls;
void line_buffer_Conv_0(stream<ACT_in>&, stream<ACT_in>&);
void weight_Conv_0(stream<WEIGHT_ITEM_c0>&);
void bias_Conv_0(stream<KERN_ITEM_c0>&);
void pe_Conv_0(stream<ACT_in>&, stream<ACT_mac>&, stream<WEIGHT_ITEM_c0>&, stream<KERN_ITEM_c0>&);
int main(int argc, char** argv) {
    stream<ACT_in> x, lb; stream<WEIGHT_ITEM_c0> w; stream<KERN_ITEM_c0> b; stream<ACT_mac> y;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    line_buffer_Conv_0(x, lb); weight_Conv_0(w); bias_Conv_0(b);
    pe_Conv_0(lb, y, w, b);
    f = fopen("y.txt", "w");
    while (!y.empty()) fprintf(f, "%.9g\n", y.read().to_double());
    fclose(f);
    return 0;
}
"""


def build_model(path):
    """Conv_0 (3 -> 4 channels, no bias) followed by MaxPool_0, saved to `path`."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w")
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("MaxPool", ["y"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    graph = helper.make_graph(nodes, "conv_no_bias",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, path)
    return model


def test_conv_without_bias_matches_onnx_runtime():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from backend import backend
    from frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        model = build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        cpp_dir = os.path.join(tmp, "out", "example_output", "Cpp")
        layer_dir = os.path.join(cpp_dir, "Conv_0")

        # reference: the Conv output "y" from ONNX Runtime
        model.graph.output.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, None))
        x = np.random.default_rng(1).standard_normal((1, 3, 6, 6)).astype(np.float32)
        y_ref = ort.InferenceSession(model.SerializeToString()).run(["y"], {"x": x})[0]

        # compile the Conv actors with the harness and run them
        with open(os.path.join(tmp, "harness.cpp"), "w") as f:
            f.write(HARNESS)
        sources = [os.path.join(layer_dir, f) for f in os.listdir(layer_dir) if f.endswith(".cpp")]
        sim = os.path.join(tmp, "sim")
        subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + layer_dir,
                        "-I" + cpp_dir] + sources + [os.path.join(tmp, "harness.cpp"), "-o", sim], check=True)
        np.savetxt(os.path.join(tmp, "x.txt"), x.transpose(0, 2, 3, 1).ravel())   # stream order (h, w, c)
        subprocess.run([sim, os.path.join(tmp, "x.txt")], cwd=tmp, check=True)
        y_hw = np.loadtxt(os.path.join(tmp, "y.txt"))

        err = np.abs(y_ref.transpose(0, 2, 3, 1).ravel() - y_hw).max()
        print(f"Conv_0 (no bias): max abs error {err:.3g}")
        assert err < TOLERANCE, f"max abs error {err:.3g} >= {TOLERANCE}"


if __name__ == "__main__":
    test_conv_without_bias_matches_onnx_runtime()
    print("PASS")
