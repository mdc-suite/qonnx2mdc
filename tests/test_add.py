"""Residual Add: the generated Add actor must match ONNX Runtime.

The model is Conv_0 -> Conv_1 -> Add_0 (Conv_0 + Conv_1) -> MaxPool_0, the shape of a
residual connection: the output of Conv_0 feeds both Conv_1 and the Add. The harness
copies the Conv_0 stream to both consumers, because no duplicate actor exists yet.

Run: python tests/test_add.py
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
void line_buffer_Conv_1(stream<ACT_c0>&, stream<ACT_c0>&);
void weight_Conv_1(stream<WEIGHT_ITEM_c1>&);
void bias_Conv_1(stream<KERN_ITEM_c1>&);
void pe_Conv_1(stream<ACT_c0>&, stream<ACT_mac>&, stream<WEIGHT_ITEM_c1>&, stream<KERN_ITEM_c1>&);
void Add_0(stream<ACT_c1>&, stream<ACT_c0>&, stream<ACT_a0>&);   // port order of the generated actor
int main(int argc, char** argv) {
    stream<ACT_in> x, lb0; stream<WEIGHT_ITEM_c0> w0; stream<KERN_ITEM_c0> b0; stream<ACT_mac> c0;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    line_buffer_Conv_0(x, lb0); weight_Conv_0(w0); bias_Conv_0(b0);
    pe_Conv_0(lb0, c0, w0, b0);
    // fan-out: the Conv_0 output goes to Conv_1 and to the Add
    stream<ACT_c0> to_conv1, to_add;
    while (!c0.empty()) { ACT_mac v = c0.read(); to_conv1.write(v); to_add.write(v); }
    stream<ACT_c0> lb1; stream<WEIGHT_ITEM_c1> w1; stream<KERN_ITEM_c1> b1; stream<ACT_mac> c1;
    line_buffer_Conv_1(to_conv1, lb1); weight_Conv_1(w1); bias_Conv_1(b1);
    pe_Conv_1(lb1, c1, w1, b1);
    stream<ACT_c1> c1_typed;
    while (!c1.empty()) c1_typed.write(c1.read());
    stream<ACT_a0> s;
    Add_0(c1_typed, to_add, s);
    f = fopen("s.txt", "w");
    while (!s.empty()) fprintf(f, "%.9g\n", s.read().to_double());
    fclose(f);
    return 0;
}
"""


def build_model(path):
    """Conv_0 (3 -> 4), Conv_1 (4 -> 4), Add_0 = Conv_0 + Conv_1, MaxPool_0; saved to `path`."""
    rng = np.random.default_rng(0)

    def tensor(name, shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)

    def conv(inp, out, w, b, name):
        return helper.make_node("Conv", [inp, w, b], [out], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                strides=[1, 1], group=1, dilations=[1, 1], name=name)

    nodes = [
        conv("x", "y", "w0", "b0", "Conv_0"),
        conv("y", "z", "w1", "b1", "Conv_1"),
        helper.make_node("Add", ["y", "z"], ["s"], name="Add_0"),
        helper.make_node("MaxPool", ["s"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    weights = [tensor("w0", (4, 3, 3, 3)), tensor("b0", (4,)), tensor("w1", (4, 4, 3, 3)), tensor("b1", (4,))]
    graph = helper.make_graph(nodes, "add",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, path)
    return model


def test_add_matches_onnx_runtime():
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

        # reference: the Add output "s" from ONNX Runtime
        model.graph.output.append(helper.make_tensor_value_info("s", TensorProto.FLOAT, None))
        x = np.random.default_rng(1).standard_normal((1, 3, 6, 6)).astype(np.float32)
        s_ref = ort.InferenceSession(model.SerializeToString()).run(["s"], {"x": x})[0]

        # compile every layer used by the harness; each layer folder has its own headers
        with open(os.path.join(tmp, "harness.cpp"), "w") as f:
            f.write(HARNESS)
        objects = []
        for layer in ("Conv_0", "Conv_1", "Add_0", None):
            layer_dir = os.path.join(cpp_dir, layer) if layer else tmp
            for name in os.listdir(layer_dir):
                if name.endswith(".cpp"):
                    obj = os.path.join(tmp, f"{layer}_{name}.o")
                    subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + layer_dir,
                                    "-I" + cpp_dir, "-c", os.path.join(layer_dir, name), "-o", obj], check=True)
                    objects.append(obj)
        sim = os.path.join(tmp, "sim")
        subprocess.run(["g++"] + objects + ["-o", sim], check=True)
        np.savetxt(os.path.join(tmp, "x.txt"), x.transpose(0, 2, 3, 1).ravel())   # stream order (h, w, c)
        subprocess.run([sim, os.path.join(tmp, "x.txt")], cwd=tmp, check=True)
        s_hw = np.loadtxt(os.path.join(tmp, "s.txt"))

        err = np.abs(s_ref.transpose(0, 2, 3, 1).ravel() - s_hw).max()
        print(f"Add_0: max abs error {err:.3g}")
        assert err < TOLERANCE, f"max abs error {err:.3g} >= {TOLERANCE}"


if __name__ == "__main__":
    test_add_matches_onnx_runtime()
    print("PASS")
