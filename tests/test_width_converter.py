"""Width converter actor (src/writers/WidthConverterWriter.py, src/templates/stream_width_convert.h).

For several (IN, OUT) lane pairs the generated actor is compiled with g++ and fed one image of signed
values packed IN per word (lane 0 in the low bits); the output words, unpacked OUT per word, must give
the same values in the same order. Also two images in a row (the actor is called once per image),
the CAL port sizes, and get_lane/set_lane.

Run: python tests/test_width_converter.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from writers.WidthConverterWriter import WidthConverterWriter

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")
ELEM = "ap_fixed< 9, 4, AP_RND_CONV, AP_SAT>"
TOTAL = 48

HARNESS = r"""
#include <cstdio>
#include "stream_width_convert.h"
#include "NAME.h"
int main() {
    const int IN = INL, OUT = OUTL;
    hls::stream<WORD_IN_NAME> in("in");
    hls::stream<WORD_OUT_NAME> out("out");
    int errors = 0;
    for (int image = 0; image < 2; image++) {
        for (int w = 0; w < TOTAL / IN; w++) {
            WORD_IN_NAME word = 0;
            for (int i = 0; i < IN; i++)
                set_lane<ELEM_NAME, IN>(word, i, ELEM_NAME((w * IN + i - 20 + image) * 0.25));
            in.write(word);
        }
        NAME(in, out);
        for (int w = 0; w < TOTAL / OUT; w++) {
            WORD_OUT_NAME word = out.read();
            for (int i = 0; i < OUT; i++)
                if (get_lane<ELEM_NAME, OUT>(word, i) != ELEM_NAME((w * OUT + i - 20 + image) * 0.25)) errors++;
        }
    }
    printf("errors %d left %d %d\n", errors, (int)in.size(), (int)out.size());
    return 0;
}
"""


def run_pair(tmp, in_lanes, out_lanes):
    name = f"convert_{in_lanes}_{out_lanes}"
    d = os.path.join(tmp, name)
    os.makedirs(d)
    w = WidthConverterWriter(name, ELEM, in_lanes, out_lanes, TOTAL)
    w.write_HLS(d)
    w.write_CAL(d)
    cal = open(os.path.join(d, name + ".cal")).read()
    assert f"int(size={9 * in_lanes}) input_0" in cal and f"int(size={9 * out_lanes}) output_0" in cal, cal
    src = HARNESS.replace("NAME", name).replace("INL", str(in_lanes)).replace("OUTL", str(out_lanes)) \
                 .replace("TOTAL", str(TOTAL))
    open(os.path.join(d, "main.cpp"), "w").write(src)
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o", os.path.join(d, "sim"),
                        os.path.join(d, "main.cpp"), os.path.join(d, name + ".cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    out = subprocess.run([os.path.join(d, "sim")], capture_output=True, text=True).stdout.splitlines()[0]
    assert out == "errors 0 left 0 0", (in_lanes, out_lanes, out)


def test_pairs():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    with tempfile.TemporaryDirectory() as tmp:
        for pair in ((1, 4), (4, 1), (3, 2), (2, 3), (4, 4), (6, 4), (1, 1), (16, 3)):
            run_pair(tmp, *pair)


def test_total_must_fit():
    try:
        WidthConverterWriter("c", ELEM, 4, 6, 20)       # lcm 12 does not divide 20
    except AssertionError as e:
        assert "lcm" in str(e)
    else:
        raise AssertionError("20 values accepted for lcm(4, 6) = 12")


if __name__ == "__main__":
    test_pairs()
    test_total_must_fit()
    print("PASS")
