"""Whole-network C simulation of a generated design, wired from its XDF, passing raw bits between actors.

Every instance of the XDF is compiled with g++ from its own folder; the real stream types of its ports are
read from the compiled object (nm). The harness calls the actors in network order once per image, with
streams that live across images (a word left over shows up in the next image and in the `left` count). A
word goes from producer to consumer bit for bit, as the FIFOs do in hardware: both types must have the same
width (static_assert). A producer port with several readers is copied to each of them. Network input values
are cast to ACT_in; network output words are printed as hex bits.

Used by the tests of the parallel design (step 3g): today's design and the parallel one must print the same
output bits.
"""
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")

HARNESS = r"""
#define AP_INT_MAX_W 4096
#include <cstdio>
#include <cstdlib>
#include <hls_stream.h>
#include <ap_fixed.h>
#include <ap_int.h>
#include "my_sizes.h"
#include "my_types.h"
@DECLS@
// same type: the word itself; else the same bits in the consumer's type
template<typename A> void put(hls::stream<A>& b, const A& x) { b.write(x); }
template<typename B, typename A> void put(hls::stream<B>& b, const A& x) {
    static_assert(A::width == B::width, "producer and consumer words differ in width");
    ap_uint<A::width> t = x.range(); B y; y.range() = t; b.write(y);
}
template<typename T> void out(hls::stream<T>& s) {
    while (!s.empty()) { T x = s.read(); ap_uint<T::width> t = x.range(); printf("%s\n", t.to_string(16).c_str()); }
}
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r");
    int images = atoi(argv[2]), n = atoi(argv[3]);
@STREAMS@
    for (int image = 0; image < images; image++) {
        for (int i = 0; i < n; i++) { double d; fscanf(f, "%lf", &d); ACT_in v = d; @INPUT@ }
@BODY@
        printf("image\n");
    }
    printf("left %d\n", (int)(0@LEFT@));
    return 0;
}
"""


def _split_args(text):
    args, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
            continue
        depth += (ch == "<") - (ch == ">")
        cur += ch
    return args + [cur.strip()] if cur.strip() else args


def simulate(example_output, values, images, build):
    """Run `images` images of `values` (each a flat HWC list) through the design in `example_output`.
    Returns (output hex words per image, words left on the streams at the end)."""
    cpp = os.path.join(example_output, "Cpp")
    xdf = open(os.path.join(example_output, "CAL", "XDF_file.xdf")).read()
    instances = re.findall(r'<Instance id="([^"]+)"', xdf)
    conns = re.findall(r'<Connection dst="([^"]*)" dst-port="([^"]*)" src="([^"]*)" src-port="([^"]*)"', xdf)
    os.makedirs(build, exist_ok=True)

    # the source and header of each instance, and its port names in argument order
    where, ports = {}, {}
    for folder in os.listdir(cpp):
        d = os.path.join(cpp, folder)
        if not os.path.isdir(d):
            continue
        for h in [f for f in os.listdir(d) if f.endswith(".h")]:
            for name, args in re.findall(r"void\s+(\w+)\s*\(([^)]*)\)\s*;", open(os.path.join(d, h)).read()):
                if name in instances and os.path.exists(os.path.join(d, name + ".cpp")):
                    where[name] = d
                    ports[name] = re.findall(r"stream\s*<\s*\w+\s*>\s*&\s*(\w+)", args)
    missing = [i for i in instances if i not in where]
    assert not missing, f"no source for {missing}"

    def compile_one(inst):
        obj = os.path.join(build, inst + ".o")
        r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + where[inst], "-I" + cpp,
                            "-c", os.path.join(where[inst], inst + ".cpp"), "-o", obj], capture_output=True, text=True)
        assert r.returncode == 0, (inst, r.stderr[-2000:])
        return obj

    with ThreadPoolExecutor(16) as ex:
        objs = list(ex.map(compile_one, instances))
    types = {}
    for inst, obj in zip(instances, objs):
        for line in subprocess.run(["nm", "-C", obj], capture_output=True, text=True).stdout.splitlines():
            m = re.match(r"\S+ T (\w+)\((.*)\)$", line)
            if m and m.group(1) == inst:
                args = [re.sub(r"^hls::stream<(.*), 0>&$", r"\1", a) for a in _split_args(m.group(2))]
                types[inst] = dict(zip(ports[inst], args))

    readers = defaultdict(list)
    for dst, dport, src, sport in conns:
        readers[(src, sport)].append((dst, dport))
    deps = {i: {src for dst, _, src, _ in conns if dst == i and src} for i in instances}
    order, done = [], set()
    while len(order) < len(instances):
        ready = [i for i in instances if i not in done and deps[i] <= done]
        assert ready, "cycle in the XDF"
        order += ready
        done |= set(ready)

    var = lambda inst, port: f"s_{inst}_{port}"
    is_out = {(src, sport) for _, _, src, sport in conns}
    streams, body, left = [], [], []
    for inst in order:
        for p in ports[inst]:
            streams.append(f"    static hls::stream<{types[inst][p]}> {var(inst, p)};")
            left.append(f" + {var(inst, p)}.size()")
    for inst in order:
        body.append(f"        {inst}({', '.join(var(inst, p) for p in ports[inst])});")
        for p in ports[inst]:
            if (inst, p) not in is_out:
                continue
            puts = " ".join(f"put({var(d, dp)}, x);" if d else "net.write(x);" for d, dp in readers[(inst, p)])
            body.append(f"        while (!{var(inst, p)}.empty()) {{ auto x = {var(inst, p)}.read(); {puts} }}")
            if any(not d for d, _ in readers[(inst, p)]):
                streams.append(f"    static hls::stream<{types[inst][p]}> net;")
                body.append("        out(net);")
    inputs = " ".join(f"put({var(d, dp)}, v);" for d, dp, s, _ in conns if s == "")
    decls = "\n".join(f"void {n}({', '.join(f'hls::stream<{types[n][p]}>&' for p in ports[n])});" for n in instances)
    src = HARNESS
    for key, val in [("@DECLS@", decls), ("@STREAMS@", "\n".join(streams)), ("@INPUT@", inputs),
                     ("@BODY@", "\n".join(body)), ("@LEFT@", "".join(left))]:
        src = src.replace(key, val)
    open(os.path.join(build, "harness.cpp"), "w").write(src)
    sim = os.path.join(build, "sim")
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + cpp,
                        os.path.join(build, "harness.cpp")] + objs + ["-o", sim], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    x = os.path.join(build, "x.txt")
    with open(x, "w") as f:
        for _ in range(images):
            f.write("\n".join(repr(float(v)) for v in values) + "\n")
    lines = subprocess.run([sim, x, str(images), str(len(values))], capture_output=True, text=True).stdout.splitlines()
    outs, cur = [], []
    for l in lines:
        if l == "image":
            outs.append(cur)
            cur = []
        elif l.startswith("left"):
            return outs, int(l.split()[1])
        elif not l.startswith("INFO"):
            cur.append(l)
    raise AssertionError("simulation did not finish: " + "\n".join(lines[-5:]))
