"""The Sigmoid actor must follow 1 / (1 + exp(-x)).

The lookup table covers [-16, 16) in steps of 1/32, but the index used to be computed for
[-32, 32), so every input read the entry of a value twice as large (error up to 0.15).
The index was also computed in double precision, which costs DSPs. Now it is
round((x + 16) * 32) in fixed point, and inputs outside the table clamp to 0 or 1.

The test compiles the generated Sigmoid_0 actor alone and sweeps inputs from -20 to 20.
Nearest entry on a 1/32 grid: the error is at most 0.25 (largest slope) / 64.

Run: python tests/test_sigmoid.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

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


if __name__ == "__main__":
    test_sigmoid_follows_the_function()
    print("PASS")
