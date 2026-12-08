# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

"""Whole-network C++ testbench, generated from the XDF (issue X3).

The layer folders cannot share one translation unit: each folder defines its own types (ACT_mac, WINDOW_...,
WORD..._...) and the same names differ between folders. So each folder gets an adapter, tb_<folder>.cpp,
that includes only that folder's headers, runs the folder's actors in dataflow order and exposes the ports
that leave the folder as raw ap_uint<W> streams, W from the CAL port (checked against the HLS type width by
a static_assert). Testbench_vitis_hls.cpp wires the adapters as the XDF does, bit for bit like the FIFOs of
the hardware, so it works with one value per word and with the S-wide words of the parallel design. The
streams live across images: a word left over by one image shows up in the next one and in the final count.

Build and run (g++ and the Vitis HLS include folder, no Vitis license):
    make -C Cpp -j8 HLS_INCLUDE=<Vitis_HLS>/include
    Cpp/build/testbench input.txt IMAGES VALUES_PER_IMAGE
input.txt holds the input values of the images one after the other, in (h, w, c) order. The program prints
every output word as "hex value", the line "image" after each image, then "left N" (words left on the
streams, 0 when the network consumed exactly what it was given).
"""

import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

# put(): a word goes to the next stream as the same bits; equal widths are checked at compile time
PUT = """
template<typename A> void put(hls::stream<A>& b, const A& x) { b.write(x); }
template<typename B, typename A> void put(hls::stream<B>& b, const A& x) {
    static_assert(A::width == B::width, "producer and consumer words differ in width");
    ap_uint<A::width> t = x.range(); B y; y.range() = t; b.write(y);
}
"""


class TestBenchCppWriter():

    def __init__(self, path_cpp, path_cal):
        self.path = path_cpp
        root = ET.parse(os.path.join(path_cal, "XDF_file.xdf")).getroot()
        self.instances = [i.get("id") for i in root.iter("Instance")]
        self.conns = [(c.get("dst"), c.get("dst-port"), c.get("src"), c.get("src-port")) for c in root.iter("Connection")]
        self.read_actors(path_cal)
        self.write_adapters()
        self.write_main()
        self.write_makefile()

    def read_actors(self, path_cal):
        """Folder, ports in argument order, HLS type and CAL width of every port of every XDF instance."""
        self.folder, self.ports, self.width = {}, {}, {}
        for folder in sorted(os.listdir(self.path)):
            d = os.path.join(self.path, folder)
            if not os.path.isdir(d):
                continue
            for h in sorted(f for f in os.listdir(d) if f.endswith(".h")):
                for name, args in re.findall(r"void\s+(\w+)\s*\(([^)]*)\)\s*;", open(os.path.join(d, h)).read()):
                    if name in self.instances and os.path.exists(os.path.join(d, name + ".cpp")):
                        self.folder[name] = folder
                        self.ports[name] = [(p, t) for t, p in re.findall(r"stream\s*<\s*(\w+)\s*>\s*&\s*(\w+)", args)]
        missing = [i for i in self.instances if i not in self.folder]
        if missing:
            raise ValueError(f"testbench: no HLS source for {missing}")
        for inst in self.instances:
            cal = open(os.path.join(path_cal, inst + ".cal")).read()
            for size, port in re.findall(r"int\(size=(\d+)\)\s*(\w+)", cal):
                self.width[(inst, port)] = int(size)

    def external(self, folder):
        """Ports of the folder's actors connected to another folder or to the network, as (inst, port)."""
        ext = []
        for dst, dport, src, sport in self.conns:
            if self.folder.get(dst) == folder and self.folder.get(src) != folder:
                ext.append((dst, dport))
            if self.folder.get(src) == folder and self.folder.get(dst) != folder:
                ext.append((src, sport))
        return sorted(set(ext))

    def order(self, nodes, edges):
        """Dataflow order of `nodes`, `edges` as (producer, consumer)."""
        done, out = set(), []
        while len(out) < len(nodes):
            ready = [n for n in nodes if n not in done and all(s in done for s, d in edges if d == n and s != n)]
            if not ready:
                raise ValueError("testbench: cycle in the XDF")
            out += ready
            done |= set(ready)
        return out

    def value_type(self, inst, port):
        """Value type of an output word: the element type of the layer that wrote it, behind any width
        converter (a converter moves raw bits and has no value type), WORDn_T -> T."""
        while inst.startswith("convert_"):
            inst, port = next((s, sp) for d, _, s, sp in self.conns if d == inst)
        t = dict(self.ports[inst])[port]
        return re.sub(r"^WORD\d+_", "", t)

    def folders(self):
        return sorted(set(self.folder.values()))

    def signature(self, folder):
        args = ", ".join(f"hls::stream<ap_uint<{self.width[e]}>>& {e[0]}__{e[1]}" for e in self.external(folder))
        return f"void tb_{folder}({args})"

    def write_adapters(self):
        net_out = {(src, sport) for dst, _, src, sport in self.conns if not dst}
        for folder in self.folders():
            insts = [i for i in self.instances if self.folder[i] == folder]
            edges = [(s, d) for d, _, s, _ in self.conns if s in insts and d in insts]
            ext = self.external(folder)
            typ = {(i, p): t for i in insts for p, t in self.ports[i]}
            var = lambda i, p: f"s_{i}__{p}"
            lines = ["// generated by qonnx2mdc: the actors of this folder for the whole-network testbench",
                     "#define AP_INT_MAX_W 4096", "#include <hls_stream.h>", "#include <ap_int.h>"]
            lines += [f'#include "{i}.h"' for i in insts]
            lines.append(PUT)
            for i in insts:
                for p, t in self.ports[i]:
                    lines.append(f"static hls::stream<{t}> {var(i, p)};")
            lines.append(self.signature(folder) + " {")
            for i, p in ext:
                lines.append(f'    static_assert({typ[(i, p)]}::width == {self.width[(i, p)]}, "HLS and CAL width of {i}.{p}");')
            for dst, dport, src, sport in self.conns:          # words coming from outside the folder
                if dst in insts and src not in insts:
                    lines.append(f"    while (!{dst}__{dport}.empty()) put({var(dst, dport)}, {dst}__{dport}.read());")
            outs = {(i, p) for dst, _, i, p in self.conns if i in insts}
            for i in self.order(insts, edges):
                lines.append(f"    {i}({', '.join(var(i, p) for p, _ in self.ports[i])});")
                for p, _ in self.ports[i]:
                    if (i, p) not in outs:
                        continue
                    to = [f"put({var(d, dp)}, x);" for d, dp, s, sp in self.conns if (s, sp) == (i, p) and d in insts]
                    if (i, p) in ext:
                        to.append(f"put({i}__{p}, x);")
                    lines.append(f"    while (!{var(i, p)}.empty()) {{ auto x = {var(i, p)}.read(); {' '.join(to)} }}")
            lines.append("}")
            lines.append(f"int tb_left_{folder}() {{ return 0" + "".join(f" + {var(i, p)}.size()" for i in insts for p, _ in self.ports[i]) + "; }")
            with open(os.path.join(self.path, folder, f"tb_{folder}.cpp"), "w") as f:
                f.write("\n".join(lines) + "\n")

    def write_main(self):
        folders = self.folders()
        edges = [(self.folder[s], self.folder[d]) for d, _, s, _ in self.conns if s and d]
        net_in = [(d, dp) for d, dp, s, _ in self.conns if not s]
        net_out = sorted({(s, sp) for d, _, s, sp in self.conns if not d})
        var = lambda e: f"w_{e[0]}__{e[1]}"
        lines = ["// generated by qonnx2mdc: whole-network C++ testbench (see TestBenchCppWriter.py for build and run)",
                 "#define AP_INT_MAX_W 4096", "#include <cstdio>", "#include <cstdlib>", "#include <hls_stream.h>",
                 "#include <ap_fixed.h>", "#include <ap_int.h>", '#include "my_sizes.h"', '#include "my_types.h"', PUT]
        for folder in folders:
            lines += [self.signature(folder) + ";", f"int tb_left_{folder}();"]
        lines.append("// value of a network output word in the type of the layer that computed it (from my_types.h)\n"
                     "template<typename T, int W> double value(const ap_uint<W>& t) {\n"
                     "    static_assert(T::width == W, \"output word is not one value\");\n"
                     "    T y; y.range() = t; return y.to_double();\n}")
        lines += ["int main(int argc, char** argv) {",
                  "    if (argc < 4) { printf(\"usage: %s input.txt IMAGES VALUES_PER_IMAGE\\n\", argv[0]); return 1; }",
                  "    FILE* f = fopen(argv[1], \"r\");",
                  "    if (!f) { printf(\"cannot open %s\\n\", argv[1]); return 1; }",
                  "    int images = atoi(argv[2]), n = atoi(argv[3]);"]
        for folder in folders:
            for e in self.external(folder):
                lines.append(f"    static hls::stream<ap_uint<{self.width[e]}>> {var(e)};")
        # each network input port gets words of W / ACT_in::width values (one pixel of a parallel design,
        # S values of an actor with S > 1), value 0 in the low bits
        lines += [f"    ap_uint<{self.width[e]}> in_{k} = 0; int lane_{k} = 0;" for k, e in enumerate(net_in)]
        lines += ["    for (int image = 0; image < images; image++) {",
                  "        for (int i = 0; i < n; i++) {",
                  "            double d;",
                  "            if (fscanf(f, \"%lf\", &d) != 1) { printf(\"input file too short\\n\"); return 1; }",
                  "            ACT_in v = d;"]
        for k, e in enumerate(net_in):
            lines += [f"            in_{k}.range((lane_{k} + 1) * ACT_in::width - 1, lane_{k} * ACT_in::width) = v.range();",
                      f"            if (++lane_{k} == {self.width[e]} / ACT_in::width) {{ lane_{k} = 0; put({var(e)}, in_{k}); }}"]
        lines += ["        }"]
        for folder in self.order(folders, edges):
            ext = self.external(folder)
            lines.append(f"        tb_{folder}({', '.join(var(e) for e in ext)});")
            for i, p in ext:
                if not any((s, sp) == (i, p) for _, _, s, sp in self.conns):
                    continue
                to = [f"put({var((d, dp))}, x);" for d, dp, s, sp in self.conns if (s, sp) == (i, p) and d]
                if (i, p) in net_out:
                    to.append(f'printf("%s %.10g\\n", x.to_string(16).c_str(), value<{self.value_type(i, p)}>(x));')
                lines.append(f"        while (!{var((i, p))}.empty()) {{ auto x = {var((i, p))}.read(); {' '.join(to)} }}")
        lines += ["        printf(\"image\\n\");", "    }",
                  "    int left = 0" + "".join(f" + {var(e)}.size()" for fo in folders for e in self.external(fo))
                  + "".join(f" + tb_left_{fo}()" for fo in folders) + ";",
                  "    printf(\"left %d\\n\", left);", "    return 0;", "}"]
        with open(os.path.join(self.path, "Testbench_vitis_hls.cpp"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def write_makefile(self):
        objs, rules = [], []
        for folder in self.folders():
            for src in sorted({i for i in self.instances if self.folder[i] == folder}) + [f"tb_{folder}"]:
                obj = f"$(BUILD)/{folder}/{src}.o"
                objs.append(obj)
                rules += [f"{obj}: {folder}/{src}.cpp", "\t@mkdir -p $(@D)",
                          f"\t$(CXX) $(CXXFLAGS) -I{folder} -I. -c $< -o $@"]
        text = ["# generated by qonnx2mdc: make -j8 HLS_INCLUDE=<Vitis_HLS>/include, then $(BUILD)/testbench",
                "CXX ?= g++", "HLS_INCLUDE ?= $(XILINX_HLS)/include", "BUILD ?= build",
                "CXXFLAGS = -std=c++14 -O1 -w -I$(HLS_INCLUDE)", "OBJS = " + " ".join(objs), "",
                "$(BUILD)/testbench: Testbench_vitis_hls.cpp $(OBJS)", "\t@mkdir -p $(@D)",
                "\t$(CXX) $(CXXFLAGS) -I. $^ -o $@", ""] + rules
        with open(os.path.join(self.path, "Makefile"), "w") as f:
            f.write("\n".join(text) + "\n")
