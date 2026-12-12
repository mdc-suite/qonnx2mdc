"""Parallel Gemm (GemmWriter.write_parallel, step 3f): S inputs and P outputs per stream word.

Reference: today's Gemm (one value per cycle), compiled with g++. The parallel Gemm must give bit-identical
outputs, in the same order (output word r holds outputs r * P to r * P + P - 1), on two images in a row,
read its whole input, and have the new CAL widths and a flushable pipeline (style=flp). Both weight layouts:
MatMul + Add (weights [in, out]) and a Gemm with transB = 1 (weights [out, in]).

Run: python tests/test_parallel_gemm.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_exact_add_concat_gemm import build_gemm
from test_parallel_pe import VITIS_INCLUDE

HARNESS = r"""
#include "stream_width_convert.h"
#include <cstdio>
#include "Gemm_0.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    static double v[NVALUES];
    for (int i = 0; i < NVALUES; i++) fscanf(f, "%lf", &v[i]);
    for (int image = 0; image < 2; image++) {
        hls::stream<IN_T> in; hls::stream<OUT_T> out;
        for (int i = 0; i < NVALUES / S; i++) { IN_T w = 0; @PACK@ in.write(w); }
        Gemm_0(in, out);
        while (!out.empty()) { OUT_T w = out.read(); @UNPACK@ }
        printf("left %d\n", (int)in.size());
    }
    return 0;
}
"""


def generate(tmp, trans_b):
    """Network with today's actors; returns the GemmWriter of Gemm_0 and the output folder."""
    from qonnx2mdc.writers import GemmWriter
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    made = []
    original = GemmWriter.write_HLS

    def keep(self, path):
        made.append(self)
        return original(self, path)

    GemmWriter.write_HLS = keep
    try:
        model_path = os.path.join(tmp, "m.onnx")
        build_gemm(model_path, trans_b)
        out = os.path.join(tmp, "out")
        backend(out, frontend(model_path, out))
    finally:
        GemmWriter.write_HLS = original
    return made[0], os.path.join(out, "example_output")


def run(d, values, s, p):
    """Outputs of the Gemm in folder d, per image, and the input words left. s = None: today's Gemm."""
    in_t, out_t = re.findall(r"stream\s*<\s*(\w+)\s*>", open(os.path.join(d, "Gemm_0.h")).read())
    if s is None:
        act, elem = in_t, out_t
        pack, unpack, s = f"w = ({act})v[i];", 'printf("%.12g\\n", w.to_double());', 1
    else:
        act, elem = re.sub(r"^WORD\d+_", "", in_t), re.sub(r"^WORD\d+_", "", out_t)
        pack = f"for (int l = 0; l < {s}; l++) set_lane<{act}, {s}>(w, l, ({act})v[i * {s} + l]);"
        unpack = f'for (int l = 0; l < {p}; l++) printf("%.12g\\n", get_lane<{elem}, {p}>(w, l).to_double());'
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "src", "qonnx2mdc", "templates", "stream_width_convert.h"), d)
    src = HARNESS
    for key, val in [("NVALUES", str(len(values))), ("IN_T", in_t), ("OUT_T", out_t), ("@PACK@", pack),
                     ("@UNPACK@", unpack), ("/ S;", f"/ {s};")]:
        src = src.replace(key, val)
    open(os.path.join(d, "main.cpp"), "w").write(src)
    np.savetxt(os.path.join(d, "x.txt"), values)
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o", os.path.join(d, "sim"),
                        os.path.join(d, "main.cpp"), os.path.join(d, "Gemm_0.cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = subprocess.run([os.path.join(d, "sim"), os.path.join(d, "x.txt")], capture_output=True,
                           text=True).stdout.splitlines()
    images, cur = [], []
    for l in lines:
        if l.startswith("left"):
            images.append((cur, int(l.split()[1])))
            cur = []
        elif not l.startswith("INFO"):
            cur.append(l)
    return images


# 16 inputs, 10 outputs
WIDTHS = [(1, 1), (2, 5), (4, 2), (8, 10), (16, 1), (16, 10)]


def test_parallel_gemm():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    values = np.round(np.random.default_rng(2).uniform(-8, 7.9, 16) * 16) / 16
    for trans_b in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            writer, out = generate(tmp, trans_b)
            d1 = os.path.join(out, "Cpp", "Gemm_0")
            ref = run(d1, values, None, 1)
            assert all(left == 0 for _, left in ref) and len(ref[0][0]) == 10, ref
            assert len(set(ref[0][0])) > 5, ref                     # not all zero or saturated
            old = {port: int(b) for b, port in
                   re.findall(r"int\(size=(\d+)\) (\w+)", open(os.path.join(out, "CAL", "Gemm_0.cal")).read())}
            for s, p in WIDTHS:
                d, cal = os.path.join(tmp, f"s{s}_p{p}"), os.path.join(tmp, f"cal_s{s}_p{p}")
                shutil.copytree(d1, d)
                shutil.copytree(os.path.join(out, "CAL"), cal)
                writer.write_parallel(cal, d, s, p)
                got = run(d, values, s, p)
                assert got == ref, (trans_b, s, p, got[0][0][:4], ref[0][0][:4], [l for _, l in got])
                assert "style=flp" in open(os.path.join(d, "Gemm_0.cpp")).read()
                sizes = {port: int(b) for b, port in
                         re.findall(r"int\(size=(\d+)\) (\w+)", open(os.path.join(cal, "Gemm_0.cal")).read())}
                assert sizes == {"input_0": old["input_0"] * s, "output_0": old["output_0"] * p}, sizes


if __name__ == "__main__":
    test_parallel_gemm()
    print("PASS")
