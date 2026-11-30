"""Add, Concat and Gemm use exact types instead of the default 32-bit ACT_mac.

- Add: the sum of n inputs has the largest fractional part of the inputs and their largest
  integer part plus ceil(log2(n)) bits (json ACC); with no Quant after it, that is also its output.
- Concat: one type that holds every input (largest integer and fractional parts).
- Gemm: like Conv, an exact accumulator, frac = input + weight fractional bits, integer bits from
  the largest possible sum; the product is taken in native widths. C sim must equal QONNX.

Models:
  x -> Quant_0 (8 bit, 2^-4) -> Conv_0 (8-bit weights); Add_0(Quant_0, Conv_0); Concat_0(Quant_0, Conv_0)
  x -> Quant_0 -> Flatten -> MatMul (8-bit weights, 2^-6) + bias  (becomes Gemm_0)

Run: python tests/test_exact_add_concat_gemm.py
Needs (Gemm C sim only): g++ and the Vitis HLS include folder (VITIS_INCLUDE).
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
sys.path.insert(0, os.path.dirname(__file__))

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")

GEMM_HARNESS = r"""
#include <hls_stream.h>
#include <ap_fixed.h>
#include <cstdio>
#include "my_types_Gemm_0.h"
using namespace hls;
void Gemm_0(stream<ACT_in>&, stream<ACT_g0>&);
int main(int argc, char** argv) {
    stream<ACT_in> x; stream<ACT_g0> y;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    Gemm_0(x, y);
    f = fopen("y.txt", "w");
    while (!y.empty()) fprintf(f, "%.12g\n", y.read().to_double());
    fclose(f);
    return 0;
}
"""


def quant(inp, out, scale, name):
    return helper.make_node("Quant", [inp, scale, "zero", "bits8"], [out], name=name,
                            domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")


def save(nodes, inits, inp, out, value_info, path):
    rng_inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
                 inits + [("s_in", 2.0 ** -4), ("s_w", 2.0 ** -6), ("zero", 0.0), ("bits8", 8.0)]]
    graph = helper.make_graph(nodes, "m", [helper.make_tensor_value_info(inp[0], TensorProto.FLOAT, inp[1])],
                              [helper.make_tensor_value_info(out[0], TensorProto.FLOAT, out[1])], rng_inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, s) for t, s in value_info.items()])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                      helper.make_opsetid("qonnx.custom_op.general", 1)]), path)


def build_add_concat(path):
    rng = np.random.default_rng(0)
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "Quant_1_out0", "s_w", "Quant_1"),
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                              strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
             helper.make_node("Add", ["xq", "c0"], ["a0"], name="Add_0"),
             helper.make_node("Concat", ["xq", "a0"], ["o"], axis=1, name="Concat_0")]
    save(nodes, [("w0", rng.uniform(-1, 1, (4, 4, 3, 3))), ("b0", np.zeros(4))], ("x", [1, 4, 6, 6]), ("o", [1, 8, 6, 6]),
         {"xq": [1, 4, 6, 6], "c0": [1, 4, 6, 6], "a0": [1, 4, 6, 6], "Quant_1_out0": [4, 4, 3, 3]}, path)


def build_gemm(path, trans_b=False):
    """MatMul + Add (becomes Gemm_0), or with trans_b a Gemm_0 node with transB = 1 and
    weights stored as [out, in], like a PyTorch Linear."""
    rng = np.random.default_rng(1)
    w = rng.uniform(-1, 1, (16, 10))
    b = np.round(rng.uniform(-1, 1, 10) * 64) / 64
    nodes = [quant("x", "xq", "s_in", "Quant_0"),
             helper.make_node("Flatten", ["xq"], ["f"], axis=1, name="Flatten_0"),
             quant("w", "Quant_1_out0", "s_w", "Quant_1")]
    if trans_b:
        nodes.append(helper.make_node("Gemm", ["f", "Quant_1_out0", "b"], ["o"], transB=1, name="Gemm_0"))
        save(nodes, [("w", w.T), ("b", b)], ("x", [1, 1, 4, 4]), ("o", [1, 10]),
             {"xq": [1, 1, 4, 4], "f": [1, 16], "Quant_1_out0": [10, 16]}, path)
    else:
        nodes += [helper.make_node("MatMul", ["f", "Quant_1_out0"], ["mm"], name="MatMul_0"),
                  helper.make_node("Add", ["mm", "b"], ["o"], name="Add_0")]
        save(nodes, [("w", w), ("b", b)], ("x", [1, 1, 4, 4]), ("o", [1, 10]),
             {"xq": [1, 1, 4, 4], "f": [1, 16], "mm": [1, 10], "Quant_1_out0": [16, 10]}, path)
    return np.clip(np.round(w * 64), -128, 127) / 64, b


def generate(build, tmp):
    from backend import backend
    from frontend import frontend
    model_path = os.path.join(tmp, "m.onnx")
    extra = build(model_path)
    backend(os.path.join(tmp, "out"), frontend(model_path))
    out = os.path.join(tmp, "out", "example_output")
    with open(os.path.join(out, "json.json")) as f:
        return model_path, out, json.load(f), extra


def test_add_and_concat_types():
    from test_cal_sizes import port_mismatches
    with tempfile.TemporaryDirectory() as tmp:
        _, out, sizes, _ = generate(build_add_concat, tmp)
        x_type, conv_type = sizes["Conv_0"]["INPUT"], sizes["Conv_0"]["OUTPUT"]
        frac = max(x_type[0] - x_type[1], conv_type[0] - conv_type[1])
        integer = max(x_type[1], conv_type[1]) + 1
        assert sizes["Add_0"]["ACC"] == sizes["Add_0"]["OUTPUT"] == [integer + frac, integer]
        add = sizes["Add_0"]["OUTPUT"]
        assert sizes["Concat_0"]["OUTPUT"] == [max(x_type[1], add[1]) + max(x_type[0] - x_type[1], add[0] - add[1]),
                                               max(x_type[1], add[1])]
        types = open(os.path.join(out, "Cpp", "Add_0", "my_types_Add_0.h")).read()
        assert "typedef ap_fixed< {}, {}> ACT_mac;".format(*sizes["Add_0"]["ACC"]) in types
        assert "ACT_mac" not in open(os.path.join(out, "Cpp", "Concat_0", "Concat_0.cpp")).read()
        assert not port_mismatches(out)


def test_gemm_exact_accumulator(trans_b=False):
    with tempfile.TemporaryDirectory() as tmp:
        model_path, out, sizes, (w, b) = generate(lambda p: build_gemm(p, trans_b), tmp)
        largest = 2.0 ** 3 * np.abs(w).sum(0) + np.abs(b)
        acc_int = int(np.floor(np.log2(largest.max()))) + 2
        assert sizes["Gemm_0"]["OUTPUT"] == [acc_int + 10, acc_int]
        from test_cal_sizes import port_mismatches
        assert not port_mismatches(out)

        if not os.path.isdir(VITIS_INCLUDE):
            print("SKIP Gemm C sim: Vitis HLS include folder not found:", VITIS_INCLUDE)
            return
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        d = os.path.join(out, "Cpp", "Gemm_0")
        with open(os.path.join(d, "harness.cpp"), "w") as f:
            f.write(GEMM_HARNESS)
        subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-I" + os.path.join(out, "Cpp"),
                        os.path.join(d, "Gemm_0.cpp"), os.path.join(d, "harness.cpp"), "-o", os.path.join(tmp, "sim")], check=True)
        x = (np.clip(np.round(np.random.default_rng(2).standard_normal((1, 1, 4, 4)) * 16), -128, 127) / 16).astype(np.float32)
        np.savetxt(os.path.join(tmp, "x.txt"), x.ravel())
        subprocess.run([os.path.join(tmp, "sim"), os.path.join(tmp, "x.txt")], cwd=tmp, check=True)
        ref = execute_onnx(ModelWrapper(model_path), {"x": x})["o"].ravel()
        err = np.abs(np.loadtxt(os.path.join(tmp, "y.txt")) - ref).max()
        print("Gemm_0 max error", err)
        assert err < 1e-5, err


def test_gemm_trans_b():
    """transB = 1: the weights must be transposed to the weight[in][out] layout of the actor."""
    test_gemm_exact_accumulator(trans_b=True)


if __name__ == "__main__":
    test_add_and_concat_types()
    test_gemm_exact_accumulator()
    test_gemm_trans_b()
    print("PASS")
