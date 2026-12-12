"""Parallel MaxPool (MaxPoolWriter.write_parallel, step 3f): S channels per stream word.

Reference: today's line_buffer_mp -> MaxPool chain (one value per cycle), compiled with g++. The parallel chain
(the Conv line buffer of step 3d with R = 1, then a MaxPool of one window word per cycle) must give
bit-identical outputs on two images in a row, read its whole input, and have the new CAL widths. Inputs are
negative and positive. MaxPoolWriter refuses pads, so no case has padding.

Run: python tests/test_parallel_maxpool.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_exact_add_concat_gemm import quant, save
from test_parallel_pe import VITIS_INCLUDE

HARNESS = r"""
#include "stream_width_convert.h"
#include <cstdio>
#include "line_buffer_mp_0.h"
#include "MaxPool_0.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    static double v[NVALUES];
    for (int i = 0; i < NVALUES; i++) fscanf(f, "%lf", &v[i]);
    for (int image = 0; image < 2; image++) {
        hls::stream<IN_T> in; hls::stream<MID_T> mid; hls::stream<OUT_T> out;
        for (int i = 0; i < NVALUES / S; i++) { IN_T w = 0; @PACK@ in.write(w); }
        line_buffer_mp_0(in, mid);
        MaxPool_0(mid, out);
        while (!out.empty()) { OUT_T w = out.read(); @UNPACK@ }
        printf("left %d\n", (int)(in.size() + mid.size()));
    }
    return 0;
}
"""


def generate(tmp, c, h, k, pad, stride):
    """x -> Quant -> MaxPool_0 with today's actors; returns the MaxPoolWriter and the output folder."""
    from qonnx2mdc.writers import MaxPoolWriter
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    made = []
    original = MaxPoolWriter.write_HLS

    def keep(self, path):
        made.append(self)
        return original(self, path)

    MaxPoolWriter.write_HLS = keep
    try:
        model_path = os.path.join(tmp, "m.onnx")
        ho = (h + 2 * pad - k) // stride + 1
        nodes = [quant("x", "xq", "s_in", "Quant_0"),
                 helper.make_node("MaxPool", ["xq"], ["o"], kernel_shape=[k, k], pads=[pad] * 4,
                                  strides=[stride] * 2, name="MaxPool_0")]
        save(nodes, [], ("x", [1, c, h, h]), ("o", [1, c, ho, ho]), {"xq": [1, c, h, h]}, model_path)
        out = os.path.join(tmp, "out")
        backend(out, frontend(model_path, out))
    finally:
        MaxPoolWriter.write_HLS = original
    return made[0], os.path.join(out, "example_output")


def ports(d, name):
    return re.findall(r"stream\s*<\s*(\w+)\s*>", open(os.path.join(d, name + ".h")).read())


def run(d, values, s):
    """Outputs of the chain in folder d, per image, and the words left. s = None: today's actors."""
    in_t, mid = ports(d, "line_buffer_mp_0")
    out_t = ports(d, "MaxPool_0")[1]
    if s is None:
        pack, unpack, s = f"w = ({in_t})v[i];", 'printf("%.12g\\n", w.to_double());', 1
    else:
        act, elem = re.sub(r"^WORD\d+_", "", in_t), re.sub(r"^WORD\d+_", "", out_t)
        pack = f"for (int l = 0; l < {s}; l++) set_lane<{act}, {s}>(w, l, ({act})v[i * {s} + l]);"
        unpack = f'for (int l = 0; l < {s}; l++) printf("%.12g\\n", get_lane<{elem}, {s}>(w, l).to_double());'
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "src", "qonnx2mdc", "templates", "stream_width_convert.h"), d)
    src = HARNESS
    for key, val in [("NVALUES", str(len(values))), ("IN_T", in_t), ("MID_T", mid), ("OUT_T", out_t),
                     ("@PACK@", pack), ("@UNPACK@", unpack), ("/ S;", f"/ {s};")]:
        src = src.replace(key, val)
    open(os.path.join(d, "main.cpp"), "w").write(src)
    np.savetxt(os.path.join(d, "x.txt"), values)
    cpps = [os.path.join(d, f) for f in ("main.cpp", "line_buffer_mp_0.cpp", "MaxPool_0.cpp")]
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o", os.path.join(d, "sim")]
                       + cpps, capture_output=True, text=True)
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


# (channels, size, kernel, pad, stride), [S, ...]
CASES = [((6, 8, 2, 0, 2), [1, 2, 3, 6]),
         ((4, 7, 3, 0, 2), [1, 2, 4]),          # odd size, overlapping windows
         ((4, 6, 3, 0, 1), [2])]


def test_parallel_maxpool():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(3)
    for case, widths in CASES:
        c, h, k = case[:3]
        with tempfile.TemporaryDirectory() as tmp:
            writer, out = generate(tmp, *case)
            d1 = os.path.join(out, "Cpp", "MaxPool_0")
            values = (np.round(rng.uniform(-8, 7.9, (h, h, c)) * 16) / 16).reshape(-1)
            ref = run(d1, values, None)
            assert all(left == 0 for _, left in ref) and len(ref[0][0]) > 0, (case, "today's chain")
            cal0 = os.path.join(out, "CAL")
            old = {}
            for f in ("line_buffer_mp_0", "MaxPool_0"):
                old[f] = {p: int(b) for b, p in re.findall(r"int\(size=(\d+)\) (\w+)", open(os.path.join(cal0, f + ".cal")).read())}
            for s in widths:
                d, cal = os.path.join(tmp, f"s{s}"), os.path.join(tmp, f"cal_s{s}")
                shutil.copytree(d1, d)
                shutil.copytree(cal0, cal)
                writer.write_parallel(cal, d, s)
                got = run(d, values, s)
                assert got == ref, (case, s, got[0][0][:6], ref[0][0][:6], [l for _, l in got])
                assert "style=flp" in open(os.path.join(d, "MaxPool_0.cpp")).read()
                new = {}
                for f in ("line_buffer_mp_0", "MaxPool_0"):
                    new[f] = {p: int(b) for b, p in re.findall(r"int\(size=(\d+)\) (\w+)", open(os.path.join(cal, f + ".cal")).read())}
                in_bits = old["line_buffer_mp_0"]["input_0"]
                assert new["line_buffer_mp_0"] == {"input_0": in_bits * s, "output_0": in_bits * k * k * s}, new
                assert new["MaxPool_0"] == {"input_0": in_bits * k * k * s,
                                            "output_0": old["MaxPool_0"]["output_0"] * s}, new


if __name__ == "__main__":
    test_parallel_maxpool()
    print("PASS")
