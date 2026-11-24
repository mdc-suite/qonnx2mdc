"""Grouped and depthwise Conv: the generated C++ must match ONNX Runtime.

The test builds a tiny float ONNX model with two grouped Convs
(Conv_0: 4 -> 4 channels, group=2; Conv_1: 4 -> 4 channels, group=4, i.e. depthwise),
runs qonnx2mdc on it, compiles the generated Conv actors with g++ and the Vitis HLS
headers, and compares each Conv output with ONNX Runtime.

The model ends with a MaxPool only because a Conv or Relu as last node crashes the
tool today (separate bugs). The harness stops after the two Convs.

Run: python tests/test_conv_group.py   (or python -m pytest tests/)
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE, default below).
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
TOLERANCE = 1e-2   # ap_fixed<32,16> rounding over a 3x3 window


def build_model(path):
    """Write the two-Conv test model to `path` and return it."""
    rng = np.random.default_rng(0)

    def tensor(name, shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)

    def conv(inp, out, w, b, group, name):
        return helper.make_node("Conv", [inp, w, b], [out], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                strides=[1, 1], group=group, dilations=[1, 1], name=name)

    nodes = [
        conv("x", "y", "w0", "b0", 2, "Conv_0"),
        conv("y", "z", "w1", "b1", 4, "Conv_1"),
        helper.make_node("MaxPool", ["z"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    weights = [tensor("w0", (4, 2, 3, 3)), tensor("b0", (4,)), tensor("w1", (4, 1, 3, 3)), tensor("b1", (4,))]
    graph = helper.make_graph(nodes, "conv_group",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])],
                              weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, path)
    return model


def reference(model, x):
    """Outputs of Conv_0 ("y") and Conv_1 ("z") from ONNX Runtime."""
    for name in ("y", "z"):   # expose the intermediate tensors as graph outputs
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    session = ort.InferenceSession(model.SerializeToString())
    y, z = session.run(["y", "z"], {"x": x})
    return y, z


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

// copy a stream to a file and to a second stream for the next layer
template<typename A, typename B> void tee(const char* file, stream<A>& in, stream<B>& out) {
    FILE* f = fopen(file, "w");
    while (!in.empty()) { A v = in.read(); fprintf(f, "%.9g\n", v.to_double()); out.write((B)v); }
    fclose(f);
}

int main(int argc, char** argv) {
    stream<ACT_in> x, lb0; stream<WEIGHT_ITEM_c0> w0; stream<KERN_ITEM_c0> b0; stream<ACT_mac> c0;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    line_buffer_Conv_0(x, lb0); weight_Conv_0(w0); bias_Conv_0(b0);
    pe_Conv_0(lb0, c0, w0, b0);
    stream<ACT_c0> y, lb1; stream<WEIGHT_ITEM_c1> w1; stream<KERN_ITEM_c1> b1; stream<ACT_mac> c1, z;
    tee("y.txt", c0, y);
    line_buffer_Conv_1(y, lb1); weight_Conv_1(w1); bias_Conv_1(b1);
    pe_Conv_1(lb1, c1, w1, b1);
    tee("z.txt", c1, z);
    return 0;
}
"""


def compile_and_run(cpp_dir, work, x):
    """Compile the Conv actors plus HARNESS, feed `x` in stream order, return (y, z) in stream order."""
    sources = [os.path.join(cpp_dir, layer, f) for layer in ("Conv_0", "Conv_1")
               for f in sorted(os.listdir(os.path.join(cpp_dir, layer))) if f.endswith(".cpp")]
    with open(os.path.join(work, "harness.cpp"), "w") as f:
        f.write(HARNESS)
    objects = []
    for src in sources + [os.path.join(work, "harness.cpp")]:
        obj = os.path.join(work, os.path.basename(os.path.dirname(src)) + "_" + os.path.basename(src) + ".o")
        # each layer folder has its own headers, so compile every .cpp with its own folder first
        subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + os.path.dirname(src),
                        "-I" + cpp_dir, "-c", src, "-o", obj], check=True)
        objects.append(obj)
    sim = os.path.join(work, "sim")
    subprocess.run(["g++"] + objects + ["-o", sim], check=True)

    # hardware stream order is (h, w, c); ONNX is (n, c, h, w)
    np.savetxt(os.path.join(work, "x.txt"), x.transpose(0, 2, 3, 1).ravel())
    subprocess.run([sim, os.path.join(work, "x.txt")], cwd=work, check=True, capture_output=True)
    return np.loadtxt(os.path.join(work, "y.txt")), np.loadtxt(os.path.join(work, "z.txt"))


def test_grouped_conv_matches_onnx_runtime():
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

        x = np.random.default_rng(1).standard_normal((1, 4, 6, 6)).astype(np.float32)
        y_ref, z_ref = reference(model, x)
        y_hw, z_hw = compile_and_run(cpp_dir, tmp, x)

        for name, ref, hw in (("Conv_0 (group=2)", y_ref, y_hw), ("Conv_1 (depthwise)", z_ref, z_hw)):
            err = np.abs(ref.transpose(0, 2, 3, 1).ravel() - hw).max()
            print(f"{name}: max abs error {err:.3g}")
            assert err < TOLERANCE, f"{name}: max abs error {err:.3g} >= {TOLERANCE}"


def read_define(path, name):
    """Value of `#define name value` in a generated header, as text."""
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "#define" and parts[1] == name:
                return " ".join(parts[2:])
    raise KeyError(f"{name} not found in {path}")


def test_grouped_conv_streams_only_group_weights():
    """Each weight item carries only the Co/group weights of one group, with no zero padding."""
    from backend import backend
    from frontend import frontend

    # layer, ONNX weight shape [Co, Ci/group, kh, kw], group
    layers = [("Conv_0", "c0", (4, 2, 3, 3), 2), ("Conv_1", "c1", (4, 1, 3, 3), 4)]

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        cpp_dir = os.path.join(tmp, "out", "example_output", "Cpp")

        for layer, tag, (co, ci_per_group, kh, kw), group in layers:
            sizes = os.path.join(cpp_dir, layer, f"layer_sizes_{layer}.h")
            assert int(read_define(sizes, f"group_c_{tag}")) == group
            assert int(read_define(sizes, f"in_s_d_group_c_{tag}")) == ci_per_group
            assert int(read_define(sizes, f"out_s_d_group_c_{tag}")) == co // group

            # the weight table holds Ci * kh * kw items of Co/group values: exactly the ONNX weights
            weights = read_define(os.path.join(cpp_dir, layer, f"parameters_{layer}.h"), f"WEIGHT_{layer}")
            n_values = len(weights.replace("{", " ").replace("}", " ").replace(",", " ").split())
            assert n_values == co * ci_per_group * kh * kw, f"{layer}: {n_values} weight values"


if __name__ == "__main__":
    test_grouped_conv_matches_onnx_runtime()
    test_grouped_conv_streams_only_group_weights()
    print("PASS")
