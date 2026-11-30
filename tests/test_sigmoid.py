"""The Sigmoid actor must follow 1 / (1 + exp(-x)).

The lookup table covers [-16, 16) in steps of 1/32, but the index used to be computed for
[-32, 32), so every input read the entry of a value twice as large (error up to 0.15).
The index was also computed in double precision, which costs DSPs. Now it is
round((x + 16) * 32) in fixed point, and inputs outside the table clamp to 0 or 1.

The test compiles the generated Sigmoid_0 actor alone and sweeps inputs from -20 to 20.
Nearest entry on a 1/32 grid: the error is at most 0.25 (largest slope) / 64.

A network with two Sigmoids must also compile: the table type was hardcoded to ACT_s0 (the
type of Sigmoid_0), so Sigmoid_1 did not compile, and both headers defined TABLE_SIZE.

Run: python tests/test_sigmoid.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")

HARNESS = r"""
#include <hls_stream.h>
#include <ap_fixed.h>
#include <cstdio>
#include "my_sizes.h"
#include "my_types.h"
void Sigmoid_0(hls::stream<ACT_c0>&, hls::stream<ACT_s0>&);
int main(int argc, char** argv) {
    hls::stream<ACT_c0> in; hls::stream<ACT_s0> out;
    FILE* f = fopen(argv[1], "r"); double d;
    FILE* g = fopen("x.txt", "w");
    while (fscanf(f, "%lf", &d) == 1) { ACT_c0 x = d; in.write(x); fprintf(g, "%.12g\n", x.to_double()); }
    fclose(f); fclose(g);
    Sigmoid_0(in, out);
    f = fopen("y.txt", "w");
    while (!out.empty()) fprintf(f, "%.12g\n", out.read().to_double());
    fclose(f);
    return 0;
}
"""


def test_sigmoid_follows_the_function():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from backend import backend
    from frontend import frontend
    from test_backend_checks import save_conv_then

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_then(model_path, "Sigmoid")
        backend(os.path.join(tmp, "out"), frontend(model_path))
        cpp = os.path.join(tmp, "out", "example_output", "Cpp")
        d = os.path.join(cpp, "Sigmoid_0")

        with open(os.path.join(tmp, "harness.cpp"), "w") as f:
            f.write(HARNESS)
        objects = []
        for src, inc in ((os.path.join(d, "Sigmoid_0.cpp"), d), (os.path.join(tmp, "harness.cpp"), cpp)):
            obj = src + ".o"
            subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + inc, "-I" + cpp,
                            "-c", src, "-o", obj], check=True)
            objects.append(obj)
        subprocess.run(["g++"] + objects + ["-o", os.path.join(tmp, "sim")], check=True)

        np.savetxt(os.path.join(tmp, "in.txt"), np.linspace(-20, 20, 4 * 6 * 6))   # one image: 144 values
        subprocess.run([os.path.join(tmp, "sim"), os.path.join(tmp, "in.txt")], cwd=tmp, check=True)
        x = np.loadtxt(os.path.join(tmp, "x.txt"))
        y = np.loadtxt(os.path.join(tmp, "y.txt"))
        err = np.abs(y - 1 / (1 + np.exp(-x))).max()
        print(f"Sigmoid max error {err:.5f}")
        assert err <= 0.25 / 64 + 1e-4, err


def test_two_sigmoids_compile():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from backend import backend
    from frontend import frontend

    rng = np.random.default_rng(0)
    w = {n: np.round(rng.uniform(-1, 1, (4, c, 3, 3)) * 64) / 64 for n, c in (("w0", 3), ("w1", 4))}
    nodes = [helper.make_node("Conv", ["x", "w0", "b"], ["y0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Sigmoid", ["y0"], ["s0"], name="Sigmoid_0"),
             helper.make_node("Conv", ["s0", "w1", "b"], ["y1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_1"),
             helper.make_node("Sigmoid", ["y1"], ["s1"], name="Sigmoid_1"),
             helper.make_node("MaxPool", ["s1"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])],
                              [numpy_helper.from_array(v.astype(np.float32), n) for n, v in w.items()] +
                              [numpy_helper.from_array(np.zeros(4, np.float32), "b")],
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y0", "s0", "y1", "s1")])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        cpp = os.path.join(tmp, "out", "example_output", "Cpp")
        for name in ("Sigmoid_0", "Sigmoid_1"):
            d = os.path.join(cpp, name)
            r = subprocess.run(["g++", "-std=c++14", "-w", "-I" + VITIS_INCLUDE, "-I" + d, "-I" + cpp, "-c",
                                os.path.join(d, name + ".cpp"), "-o", os.path.join(tmp, name + ".o")],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-1500:]


if __name__ == "__main__":
    test_sigmoid_follows_the_function()
    test_two_sigmoids_compile()
    print("PASS")
