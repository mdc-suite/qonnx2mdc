"""Fixed-point casts round half to even, like the QONNX Quant (rounding_mode ROUND, np.round).

AP_RND rounds a tie up (2.5 -> 3), np.round rounds it to the even neighbour (2.5 -> 2), so
with AP_RND about half of the ties end one step away from QONNX. AP_RND_CONV is half to even.

Model: x -> Quant_0 (input, 8 bit, 2^-4) -> Conv_0 (1x1, weights 0.5 and 1.5) -> Relu_0
       -> Quant_1 (8 bit, 2^-4)
An odd input step times 0.5 or 1.5 lands exactly half way between two output steps, so most
outputs are ties: the hardware output must equal the QONNX one exactly.

Run: python tests/test_rounding.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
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
void Relu_0(stream<ACT_c0>&, stream<ACT_r0>&);
int main(int argc, char** argv) {
    stream<ACT_in> x, lb; stream<WEIGHT_ITEM_c0> w; stream<KERN_ITEM_c0> b; stream<ACT_c0> y; stream<ACT_r0> r;
    FILE* f = fopen(argv[1], "r"); double d;
    while (fscanf(f, "%lf", &d) == 1) x.write((ACT_in)d);
    fclose(f);
    line_buffer_Conv_0(x, lb); weight_Conv_0(w); bias_Conv_0(b);
    pe_Conv_0(lb, y, w, b);
    Relu_0(y, r);
    f = fopen("r.txt", "w");
    while (!r.empty()) fprintf(f, "%.12g\n", r.read().to_double());
    fclose(f);
    return 0;
}
"""


def build_model(path):
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w0", np.array([0.5, 1.5]).reshape(2, 1, 1, 1)), ("b0", np.zeros(2)),
              ("s_in", 2.0 ** -4), ("s_w", 2.0 ** -6), ("zero", 0.0), ("bits8", 8.0))]

    def quant(inp, out, scale, name):
        return helper.make_node("Quant", [inp, scale, "zero", "bits8"], [out], name=name,
                                domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")

    nodes = [
        quant("x", "xq", "s_in", "Quant_0"),
        quant("w0", "Quant_2_out0", "s_w", "Quant_2"),
        helper.make_node("Conv", ["xq", "Quant_2_out0", "b0"], ["y"], kernel_shape=[1, 1], pads=[0, 0, 0, 0],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Relu", ["y"], ["r"], name="Relu_0"),
        quant("r", "o", "s_in", "Quant_1"),
    ]
    shapes = {"xq": [1, 1, 4, 4], "Quant_2_out0": [2, 1, 1, 1], "y": [1, 2, 4, 4], "r": [1, 2, 4, 4]}
    graph = helper.make_graph(nodes, "rounding",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 2, 4, 4])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, s) for t, s in shapes.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def test_ties_round_to_even():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from backend import backend
    from frontend import frontend
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.onnx_exec import execute_onnx

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        cpp = os.path.join(tmp, "out", "example_output", "Cpp")

        # odd multiples of 2^-4, positive (the Relu keeps them): every product is a tie
        x = (np.arange(16, dtype=np.float32) * 2 + 1).reshape(1, 1, 4, 4) / 16
        ref = execute_onnx(ModelWrapper(model_path), {"x": x})["o"]

        with open(os.path.join(tmp, "harness.cpp"), "w") as f:
            f.write(HARNESS)
        objects = []
        for layer in ("Conv_0", "Relu_0", None):
            d = os.path.join(cpp, layer) if layer else tmp
            for name in [n for n in os.listdir(d) if n.endswith(".cpp")]:
                obj = os.path.join(tmp, f"{layer}_{name}.o")
                subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-I" + cpp,
                                "-c", os.path.join(d, name), "-o", obj], check=True)
                objects.append(obj)
        subprocess.run(["g++"] + objects + ["-o", os.path.join(tmp, "sim")], check=True)
        np.savetxt(os.path.join(tmp, "x.txt"), x.transpose(0, 2, 3, 1).ravel())
        subprocess.run([os.path.join(tmp, "sim"), os.path.join(tmp, "x.txt")], cwd=tmp, check=True)

        hw = np.loadtxt(os.path.join(tmp, "r.txt"))
        diff = np.abs(hw - ref.transpose(0, 2, 3, 1).ravel())
        print(f"{(diff > 0).sum()} of {diff.size} outputs differ from QONNX")
        assert diff.max() == 0, diff.max()


if __name__ == "__main__":
    test_ties_round_to_even()
    print("PASS")
