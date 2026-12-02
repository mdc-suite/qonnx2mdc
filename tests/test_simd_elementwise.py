"""Element-wise actors with S values per stream word (HLSWriter.apply_simd, step 3c).

Model: x -> Quant_0 -> Conv_0 (6 -> 6, 3x3) -> BatchNormalization_0 -> Relu_0 -> Add_0(Quant_0, Relu_0)
-> Concat_0(Quant_0, Add_0) -> GlobalAveragePool_0. The network is generated with S = 1 and with S = 2,
3 and 6 on Relu, BN, Add, Concat and GAP. Each of these actors is compiled with g++ at S = 1 and at S,
fed the same random values (packed S per word, lane 0 in the low bits), and must give bit-identical
outputs. The CAL ports must be S times wider, and stream_width_convert.h (AP_INT_MAX_W) the first include.
A Conv or Sigmoid with S > 1 is refused.

Run: python tests/test_simd_elementwise.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_exact_add_concat_gemm import quant, save

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")
ACTORS = ["BatchNormalization_0", "Relu_0", "Add_0", "Concat_0", "GlobalAveragePool_0"]


def build(path):
    rng = np.random.default_rng(3)
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "Quant_1_out0", "s_w", "Quant_1"),
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                              strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
             helper.make_node("BatchNormalization", ["c0", "g", "be", "mu", "var"], ["bn"], name="BatchNormalization_0"),
             helper.make_node("Relu", ["bn"], ["r"], name="Relu_0"),
             helper.make_node("Add", ["xq", "r"], ["a"], name="Add_0"),
             helper.make_node("Concat", ["xq", "a"], ["cat"], axis=1, name="Concat_0"),
             helper.make_node("GlobalAveragePool", ["cat"], ["o"], name="GlobalAveragePool_0")]
    shape = [1, 6, 4, 4]
    save(nodes, [("w0", rng.uniform(-1, 1, (6, 6, 3, 3))), ("b0", np.zeros(6)), ("g", rng.uniform(0.5, 2, 6)),
                 ("be", rng.uniform(-1, 1, 6)), ("mu", rng.uniform(-1, 1, 6)), ("var", rng.uniform(0.5, 2, 6))],
         ("x", shape), ("o", [1, 12, 1, 1]),
         {"xq": shape, "c0": shape, "bn": shape, "r": shape, "a": shape, "cat": [1, 12, 4, 4],
          "Quant_1_out0": [6, 6, 3, 3]}, path)


def generate(tmp, model_path, simd):
    from backend import backend
    from frontend import frontend
    out = os.path.join(tmp, "out_s%d" % (max(simd.values()) if simd else 1))
    model = frontend(model_path, out)
    backend(out, model, simd=simd)
    return model, os.path.join(out, "example_output")


def ports(header, name):
    args = re.search(r"void\s+" + name + r"\s*\((.*?)\)\s*;", header, re.S).group(1)
    return re.findall(r"stream\s*<\s*(\w+)\s*>\s*&\s*(\w+)", args)


def harness(name, types, counts, s):
    """main(): reads the input values from argv[1], prints every output value."""
    ins = [(t, p) for t, p in types if p.startswith("input_")]
    out_t = dict((p, t) for t, p in types)["output_0"]
    word = (lambda t: f"WORD{s}_{t}") if s > 1 else (lambda t: t)
    lines = ['#include <cstdio>', '#include "stream_width_convert.h"' if s > 1 else "", f'#include "{name}.h"',
             "int main(int argc, char** argv) {", '    FILE* f = fopen(argv[1], "r"); double d;']
    for i, (t, p) in enumerate(ins):
        lines.append(f"    hls::stream<{word(t)}> in{i};")
        if s > 1:
            lines.append(f"    for (int k = 0; k < {counts[i] // s}; k++) {{ {word(t)} w = 0; for (int l = 0; l < {s}; l++) "
                         f"{{ fscanf(f, \"%lf\", &d); set_lane<{t}, {s}>(w, l, ({t})d); }} in{i}.write(w); }}")
        else:
            lines.append(f"    for (int k = 0; k < {counts[i]}; k++) {{ fscanf(f, \"%lf\", &d); in{i}.write(({t})d); }}")
    lines.append(f"    hls::stream<{word(out_t)}> out;")
    lines.append(f"    {name}({', '.join(f'in{i}' for i in range(len(ins)))}, out);")
    if s > 1:
        lines.append(f"    while (!out.empty()) {{ {word(out_t)} w = out.read(); for (int l = 0; l < {s}; l++) "
                     f"printf(\"%.12g\\n\", get_lane<{out_t}, {s}>(w, l).to_double()); }}")
    else:
        lines.append('    while (!out.empty()) printf("%.12g\\n", out.read().to_double());')
    lines.append("    return 0;\n}\n")
    return "\n".join(lines)


def run_actor(out, name, counts, s, values):
    d = os.path.join(out, "Cpp", name)
    # element types: the S header declares WORD<S>_<element type> streams
    types = [(re.sub(r"^WORD\d+_", "", t), p) for t, p in ports(open(os.path.join(d, name + ".h")).read(), name)]
    open(os.path.join(d, "main.cpp"), "w").write(harness(name, types, counts, s))
    np.savetxt(os.path.join(d, "in.txt"), values)
    exe = os.path.join(d, "sim")
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o", exe,
                        os.path.join(d, "main.cpp"), os.path.join(d, name + ".cpp")], capture_output=True, text=True)
    assert r.returncode == 0, (name, s, r.stderr[-1500:])
    res = subprocess.run([exe, os.path.join(d, "in.txt")], capture_output=True, text=True).stdout
    return [l for l in res.splitlines() if not l.startswith("INFO")]


def cal_sizes(out, name):
    return [int(n) for n in re.findall(r"int\(size=(\d+)\)", open(os.path.join(out, "CAL", name + ".cal")).read())]


def test_simd_matches_s1():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build(model_path)
        model, out1 = generate(tmp, model_path, {})
        nodes = {n.name: n for n in model.graph.node}
        counts = {a: [int(np.prod(model.get_tensor_shape(t))) for t in nodes[a].input
                      if model.get_initializer(t) is None] for a in ACTORS}
        values = {a: np.round(rng.uniform(-6, 6, sum(counts[a])) * 64) / 64 for a in ACTORS}
        ref = {a: run_actor(out1, a, counts[a], 1, values[a]) for a in ACTORS}
        for s in (2, 3, 6):
            _, out_s = generate(tmp, model_path, {a: s for a in ACTORS})
            for a in ACTORS:
                got = run_actor(out_s, a, counts[a], s, values[a])
                assert got == ref[a] and len(got) > 0, (a, s, got[:5], ref[a][:5])
                assert cal_sizes(out_s, a) == [n * s for n in cal_sizes(out1, a)], (a, s)
                # first include: it sets AP_INT_MAX_W before ap_int, so words over 1024 bits compile
                assert open(os.path.join(out_s, "Cpp", a, a + ".cpp")).read().startswith(
                    '#include "stream_width_convert.h"'), a


def test_unsupported_refused():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build(model_path)
        try:
            generate(tmp, model_path, {"Conv_0": 2})
        except NotImplementedError as e:
            assert "Conv_0" in str(e)
        else:
            raise AssertionError("Conv_0 with S = 2 accepted")


if __name__ == "__main__":
    test_simd_matches_s1()
    test_unsupported_refused()
    print("PASS")
