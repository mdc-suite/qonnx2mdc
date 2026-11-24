"""A quantised Conv accumulates in native widths into an exact accumulator, and the
GlobalAveragePool sums exactly and multiplies by 1/(H*W).

The Conv output type is the exact accumulator: fractional bits = input + coefficient
fractional bits, integer bits from the largest possible sum max|x| * sum|w| + |b|.
So the hardware Conv output must equal the QONNX one (up to float32 noise).

Model: x -> Quant_0 (input, 8 bit, 2^-4) -> Conv_0 (8-bit weights, 2^-6) -> GlobalAveragePool_0
       -> Quant_2 (8 bit, 2^-5) -> Conv_1 (1x1)

Run: python tests/test_accumulator.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")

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
void pe_Conv_0(stream<ACT_in>&, stream<ACT_c0>&, stream<WEIGHT_ITEM_c0>&, stream<KERN_ITEM_c0>&);
void GlobalAveragePool_0(stream<ACT_c0>&, stream<ACT_gap0>&);
int main(int argc, char** argv) {
    stream<ACT_in> x, lb; stream<WEIGHT_ITEM_c0> w; stream<KERN_ITEM_c0> b; stream<ACT_c0> y, y2; stream<ACT_gap0> g;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    line_buffer_Conv_0(x, lb); weight_Conv_0(w); bias_Conv_0(b);
    pe_Conv_0(lb, y, w, b);
    f = fopen("y.txt", "w");
    while (!y.empty()) { ACT_c0 v = y.read(); fprintf(f, "%.12g\n", v.to_double()); y2.write(v); }
    fclose(f);
    GlobalAveragePool_0(y2, g);
    f = fopen("g.txt", "w");
    while (!g.empty()) fprintf(f, "%.12g\n", g.read().to_double());
    fclose(f);
    return 0;
}
"""


def build_model(path):
    rng = np.random.default_rng(0)
    w0 = rng.uniform(-1, 1, (4, 3, 3, 3))
    b0 = np.round(rng.uniform(-1, 1, 4) * 64) / 64     # on the weight grid: the hardware casts it there
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w0", w0), ("b0", b0), ("w1", rng.uniform(-1, 1, (10, 4, 1, 1))), ("b1", np.zeros(10)),
              ("s_in", 2.0 ** -4), ("s_w", 2.0 ** -6), ("s_g", 2.0 ** -5), ("zero", 0.0), ("bits8", 8.0))]

    def quant(inp, out, scale, name):
        return helper.make_node("Quant", [inp, scale, "zero", "bits8"], [out], name=name,
                                domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")

    nodes = [
        quant("x", "xq", "s_in", "Quant_0"),
        quant("w0", "Quant_1_out0", "s_w", "Quant_1"),
        helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("GlobalAveragePool", ["y"], ["g"], name="GlobalAveragePool_0"),
        quant("g", "gq", "s_g", "Quant_2"),
        quant("w1", "Quant_3_out0", "s_w", "Quant_3"),
        helper.make_node("Conv", ["gq", "Quant_3_out0", "b1"], ["o"], kernel_shape=[1, 1], pads=[0, 0, 0, 0],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_1"),
    ]
    shapes = {"xq": [1, 3, 6, 6], "Quant_1_out0": [4, 3, 3, 3], "y": [1, 4, 6, 6], "g": [1, 4, 1, 1],
              "gq": [1, 4, 1, 1], "Quant_3_out0": [10, 4, 1, 1]}
    graph = helper.make_graph(nodes, "accumulator",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 10, 1, 1])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, s) for t, s in shapes.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)
    return np.clip(np.round(w0 * 64), -128, 127) / 64, b0


def test_exact_accumulator_and_average_pool():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from backend import backend
    from frontend import frontend
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.onnx_exec import execute_onnx

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        w0, b0 = build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        out = os.path.join(tmp, "out", "example_output")
        cpp = os.path.join(out, "Cpp")

        # accumulator width: input <8,4> (4 fractional bits), weights <8,2> (6 fractional bits)
        largest = 2.0 ** 3 * np.abs(w0).reshape(4, -1).sum(1) + np.abs(b0)
        acc_int = int(np.floor(np.log2(largest.max()))) + 2
        with open(os.path.join(out, "json.json")) as f:
            assert json.load(f)["Conv_0"]["OUTPUT"] == [acc_int + 10, acc_int]

        # the pe multiplies in native widths
        pe = open(os.path.join(cpp, "Conv_0", "pe_Conv_0.cpp")).read()
        assert "(ACT_mac)*current" not in pe and "*current * kern[k]" in pe

        # input already on the 2^-4 grid: the host sends quantised data
        x = np.clip(np.round(np.random.default_rng(1).standard_normal((1, 3, 6, 6)) * 16), -128, 127) / 16
        x = x.astype(np.float32)
        ctx = execute_onnx(ModelWrapper(model_path), {"x": x}, return_full_exec_context=True)

        with open(os.path.join(tmp, "harness.cpp"), "w") as f:
            f.write(HARNESS)
        objects = []
        for layer in ("Conv_0", "GlobalAveragePool_0", None):
            d = os.path.join(cpp, layer) if layer else tmp
            for name in [n for n in os.listdir(d) if n.endswith(".cpp")]:
                obj = os.path.join(tmp, f"{layer}_{name}.o")
                subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-I" + cpp,
                                "-c", os.path.join(d, name), "-o", obj], check=True)
                objects.append(obj)
        subprocess.run(["g++"] + objects + ["-o", os.path.join(tmp, "sim")], check=True)
        np.savetxt(os.path.join(tmp, "x.txt"), x.transpose(0, 2, 3, 1).ravel())
        subprocess.run([os.path.join(tmp, "sim"), os.path.join(tmp, "x.txt")], cwd=tmp, check=True)

        y_err = np.abs(np.loadtxt(os.path.join(tmp, "y.txt")) - ctx["y"].transpose(0, 2, 3, 1).ravel()).max()
        g_err = np.abs(np.loadtxt(os.path.join(tmp, "g.txt")) - ctx["gq"].ravel()).max()
        print(f"Conv_0 max error {y_err:.3g}, GlobalAveragePool_0 + Quant max error {g_err:.3g}")
        assert y_err < 1e-5, y_err            # exact up to float32 noise in QONNX
        assert g_err <= 2.0 ** -5, g_err      # at most one output step (rounding of ties)


if __name__ == "__main__":
    test_exact_accumulator_and_average_pool()
    print("PASS")
