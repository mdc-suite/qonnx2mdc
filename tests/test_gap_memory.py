"""GlobalAveragePool keeps its channel sums in memory, not in registers.

Fully partitioned, the 1280 sums of the MobileNetV2 ImageNet GlobalAveragePool took 45 k LUT and 20 k FF
in HLS (15 k LUT after Vivado). In memory they take 539 LUT, 123 FF and 2 BRAM18 at the same latency.
Each sum is read and written again C/S loop iterations later: the source gives HLS that distance, so the
loop keeps II = 1 and a short distance (few channels) still schedules correctly. Bit-exactness at S = 1,
2, 3 and 6 is checked by test_simd_elementwise.

Model: the one of test_simd_elementwise (GlobalAveragePool over 12 channels).

Run: python tests/test_gap_memory.py
"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_simd_elementwise import ACTORS, build, generate


def test_sums_in_memory():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build(model_path)
        for s in (1, 2, 3):
            _, out = generate(tmp, model_path, {a: s for a in ACTORS} if s > 1 else {})
            src = open(os.path.join(out, "Cpp", "GlobalAveragePool_0", "GlobalAveragePool_0.cpp")).read()
            assert not re.search(r"ARRAY_PARTITION[^\n]*complete[^\n]*sum", src), (s, src)
            assert re.findall(r"DEPENDENCE variable=sum inter true distance=(\d+)", src) == [str(12 // s)], (s, src)
            assert "UNROLL\n\t\tsum[c] = 0" not in src and "sum[count] = 0" not in src, (s, "clear loop left")


if __name__ == "__main__":
    test_sums_in_memory()
    print("PASS")
