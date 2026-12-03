"""raw_rom stores ROM values as raw integers that give the same fixed-point value as the C++ literal did.

The weight and bias ROMs of the parallel Conv and Gemm were written as ap_fixed literals; on the 1.28 M
coefficients of an ImageNet classifier g++ ran out of memory. raw_rom writes the raw bits instead (rounded half
to even, saturated, as the AP_RND_CONV, AP_SAT cast does) and the actor rebuilds the value with from_raw.
Checked with g++ for signed and unsigned types, negative and positive integer bits: values on the grid,
ties between two steps, and values out of range, each against the cast of the same literal.

Run: python tests/test_raw_rom.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from netsim import VITIS_INCLUDE
from writers.ConvWriter import raw_rom

TEMPLATES = os.path.join(os.path.dirname(__file__), "..", "src", "templates")


def test_raw_rom_matches_literal_cast():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    cases = [("ap_fixed", 8, -1), ("ap_fixed", 4, 2), ("ap_ufixed", 6, 3), ("ap_fixed", 12, 5)]
    src = ['#include "stream_width_convert.h"', "#include <cstdio>", "int main() { int bad = 0;"]
    for k, (kind, bits, integer) in enumerate(cases):
        step = 2.0 ** (integer - bits)
        grid = np.arange(-2 ** (bits - 1), 2 ** (bits - 1)) * step
        values = np.concatenate([grid, grid + step / 2, grid + step / 4,        # ties, between steps
                                 [2.0 ** integer * 3, -(2.0 ** integer) * 3, 0.0]])  # out of range
        coeff = f"COEFF_{k}"
        typedef = f"typedef {kind}<{bits}, {integer}, AP_RND_CONV, AP_SAT> {coeff};"
        rom = raw_rom(f"rom{k}", values.reshape(-1, 1), coeff, typedef).replace("#pragma", "// #pragma")
        lit = ", ".join(repr(float(v)) for v in values)
        src += ["{", typedef, rom, f"const double lit[{len(values)}] = {{{lit}}};",
                f"for (int i = 0; i < {len(values)}; i++) {{ {coeff} a = from_raw<{coeff}>(rom{k}[i][0]); "
                f"{coeff} b = ({coeff})lit[i]; if (a != b) {{ bad++; "
                f'printf("{coeff} %f: %f != %f\\n", lit[i], a.to_double(), b.to_double()); }} }}', "}"]
    src += ['printf("bad %d\\n", bad); return bad != 0; }']
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = os.path.join(tmp, "t.cpp"), os.path.join(tmp, "t")
        open(cpp, "w").write("\n".join(src))
        r = subprocess.run(["g++", "-std=c++14", "-w", "-I" + VITIS_INCLUDE, "-I" + TEMPLATES, cpp, "-o", exe],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        out = subprocess.run([exe], capture_output=True, text=True).stdout
        assert out.strip().endswith("bad 0"), out[-2000:]


if __name__ == "__main__":
    test_raw_rom_matches_literal_cast()
    print("PASS")
