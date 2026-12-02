"""Parallel pe, weight and bias actors of a Conv (ConvWriter.write_parallel_pe, step 3e).

Reference: today's line buffer -> pe chain (one value per cycle), compiled with g++. The parallel chain,
write_parallel_line_buffer(S, R = Co/P) -> write_parallel_pe(S, P), must give bit-identical outputs, in
the same channel order (output word r holds channels r * P to r * P + P - 1), on two images in a row,
and leave no word unread on any stream. The CAL ports must have the new widths, and the pe loop must be a
flushable pipeline (style=flp).

Run: python tests/test_parallel_pe.py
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

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")


def build(path, ci, co, h, k, pad, stride, group):
    rng = np.random.default_rng(0)
    ho = (h + 2 * pad - k) // stride + 1
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "Quant_1_out0", "s_w", "Quant_1"),
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["o"], kernel_shape=[k, k], pads=[pad] * 4,
                              strides=[stride] * 2, group=group, dilations=[1, 1], name="Conv_0")]
    save(nodes, [("w0", rng.uniform(-1, 1, (co, ci // group, k, k))),
                 ("b0", np.round(rng.uniform(-1, 1, co) * 64) / 64)],
         ("x", [1, ci, h, h]), ("o", [1, co, ho, ho]),
         {"xq": [1, ci, h, h], "Quant_1_out0": [co, ci // group, k, k]}, path)


def generate(tmp, case):
    """Network with today's actors; returns the ConvWriter of Conv_0 and the output folder."""
    from writers import ConvWriter
    from backend import backend
    from frontend import frontend
    made = []
    original = ConvWriter.write_HLS

    def keep(self, path):
        made.append(self)
        return original(self, path)

    ConvWriter.write_HLS = keep
    try:
        model_path = os.path.join(tmp, "m.onnx")
        build(model_path, *case)
        out = os.path.join(tmp, "out")
        backend(out, frontend(model_path, out))
    finally:
        ConvWriter.write_HLS = original
    return made[0], os.path.join(out, "example_output")


HARNESS = r"""
#include <cstdio>
#include <hls_stream.h>
@INCLUDE@
#include "line_buffer_Conv_0.h"
#include "weight_Conv_0.h"
#include "bias_Conv_0.h"
#include "pe_Conv_0.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    static double v[NVALUES];
    for (int i = 0; i < NVALUES; i++) fscanf(f, "%lf", &v[i]);
    for (int image = 0; image < 2; image++) {
        hls::stream<IN_T> in; hls::stream<MID_T> mid; hls::stream<W_T> wst; hls::stream<B_T> bst;
        hls::stream<OUT_T> out;
        for (int i = 0; i < NVALUES / S; i++) { IN_T w = 0; @PACK@ in.write(w); }
        line_buffer_Conv_0(in, mid);
        weight_Conv_0(wst);
        bias_Conv_0(bst);
        pe_Conv_0(mid, out, wst, bst);
        while (!out.empty()) { OUT_T w = out.read(); @UNPACK@ }
        printf("left %d\n", (int)(in.size() + mid.size() + wst.size() + bst.size()));
    }
    return 0;
}
"""


def streams(d, name, header):
    args = re.search(r"void\s+" + name + r"\s*\((.*?)\)\s*;", open(os.path.join(d, header)).read(), re.S).group(1)
    return [t for t, _ in re.findall(r"stream\s*<\s*(\w+)\s*>\s*&\s*(\w+)", args)]


def run(d, values, act, s, p):
    """Outputs of the chain in folder d, per image, and the words left on its streams.
    s = None: today's actors (one value per word)."""
    mid, out_t, w_t, b_t = streams(d, "pe_Conv_0", "pe_Conv_0.h")
    in_t = streams(d, "line_buffer_Conv_0", "line_buffer_Conv_0.h")[0]
    elem = re.sub(r"^WORD\d+_", "", out_t)
    if s is None:
        pack, unpack, s, include = f"w = ({act})v[i];", 'printf("%.12g\\n", w.to_double());', 1, ""
    else:
        pack = f"for (int l = 0; l < {s}; l++) set_lane<{act}, {s}>(w, l, ({act})v[i * {s} + l]);"
        unpack = f'for (int l = 0; l < {p}; l++) printf("%.12g\\n", get_lane<{elem}, {p}>(w, l).to_double());'
        include = '#include "stream_width_convert.h"'
    src = HARNESS
    for key, val in [("@INCLUDE@", include), ("NVALUES", str(len(values))), ("IN_T", in_t), ("MID_T", mid),
                     ("W_T", w_t), ("B_T", b_t), ("OUT_T", out_t), ("@PACK@", pack), ("@UNPACK@", unpack),
                     ("/ S;", f"/ {s};")]:
        src = src.replace(key, val)
    open(os.path.join(d, "main.cpp"), "w").write(src)
    np.savetxt(os.path.join(d, "x.txt"), values)
    cpps = [os.path.join(d, f) for f in ("main.cpp", "line_buffer_Conv_0.cpp", "weight_Conv_0.cpp",
                                         "bias_Conv_0.cpp", "pe_Conv_0.cpp")]
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o",
                        os.path.join(d, "sim")] + cpps, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = subprocess.run([os.path.join(d, "sim"), os.path.join(d, "x.txt")], capture_output=True,
                           text=True).stdout.splitlines()
    images, cur = [], []
    for l in lines:
        if l.startswith("INFO"):
            continue
        if l.startswith("left"):
            images.append((cur, int(l.split()[1])))
            cur = []
        else:
            cur.append(l)
    return images


# (Ci, Co, size, kernel, pad, stride, group), [(S, P), ...]
CASES = [((6, 4, 6, 3, 1, 1, 1), [(1, 1), (2, 2), (3, 4), (6, 1)]),
         ((6, 6, 7, 3, 1, 2, 6), [(1, 1), (2, 2), (3, 3), (6, 6)]),         # depthwise, stride 2, odd size
         ((4, 6, 5, 1, 0, 1, 1), [(1, 1), (2, 3), (4, 6)]),
         ((16, 8, 4, 3, 1, 1, 1), [(8, 4)])]                # 2304-bit weight words (above the default 1024)


def test_parallel_pe():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(1)
    for case, widths in CASES:
        ci, co, h, k = case[:4]
        dw = case[6] > 1
        with tempfile.TemporaryDirectory() as tmp:
            writer, out = generate(tmp, case)
            d1 = os.path.join(out, "Cpp", "Conv_0")
            act = streams(d1, "line_buffer_Conv_0", "line_buffer_Conv_0.h")[0]
            values = (np.round(rng.uniform(-8, 7.9, (h, h, ci)) * 16) / 16).reshape(-1)
            ref = run(d1, values, act, None, 1)
            assert all(left == 0 for _, left in ref) and len(ref[0][0]) > 0, (case, "today's chain")
            for s, p in widths:
                d = os.path.join(tmp, f"s{s}_p{p}")
                cal = os.path.join(tmp, f"cal_s{s}_p{p}")
                shutil.copytree(d1, d)
                shutil.copytree(os.path.join(out, "CAL"), cal)
                writer.write_parallel_line_buffer(cal, d, s, 1 if dw else co // p)
                writer.write_parallel_pe(cal, d, s, p)
                got = run(d, values, act, s, p)
                # a pipeline of the default style let the next image overlap the drain of the last one (cosim)
                assert "style=flp" in open(os.path.join(d, "pe_Conv_0.cpp")).read()
                assert got == ref, (case, s, p, got[0][0][:6], ref[0][0][:6], [l for _, l in got])
                sizes = {}
                for f in ("pe_Conv_0", "weight_Conv_0", "bias_Conv_0"):
                    text = open(os.path.join(cal, f + ".cal")).read()
                    sizes.update((port, int(b)) for b, port in re.findall(r"int\(size=(\d+)\) (\w+)", text))
                old = dict((port, int(b)) for b, port in
                           re.findall(r"int\(size=(\d+)\) (\w+)", open(os.path.join(out, "CAL", "pe_Conv_0.cal")).read()))
                coeff = old["bias_Conv_0_r"] // co
                assert sizes["input_0"] == old["input_0"] * k * k * s, (case, sizes)
                assert sizes["output_0"] == old["output_0"] * p, (case, sizes)
                assert sizes["weight_Conv_0_r"] == coeff * k * k * s * (1 if dw else p), (case, sizes)
                assert sizes["bias_Conv_0_r"] == coeff * p, (case, sizes)


def test_unsupported_refused():
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (4, 4, 5, 3, 1, 1, 2))
        try:
            writer.write_parallel_pe(os.path.join(out, "CAL"), os.path.join(out, "Cpp", "Conv_0"), 1, 1)
        except NotImplementedError as e:
            assert "group 2" in str(e)
        else:
            raise AssertionError("group 2 accepted")


if __name__ == "__main__":
    test_parallel_pe()
    test_unsupported_refused()
    print("PASS")
