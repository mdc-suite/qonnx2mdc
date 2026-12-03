"""The generated whole-network testbench (Cpp/Testbench_vitis_hls.cpp, issue X3) compiles and runs.

Model: the pool model of test_parallel_backend (Conv, BN, Relu, MaxPool, Conv, Gemm, Sigmoid), today's
design. Two different images in one run give the same output words as each image alone, and different words
from each other: the streams carry no state from one image to the next, and the input of each image is used.
The parallel designs are run through the same testbench in test_parallel_backend.py.

Run: python tests/test_testbench.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from netsim import VITIS_INCLUDE, simulate
from test_parallel_backend import build_pool, design


def test_two_images():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(3)
    images = np.round(rng.uniform(-8, 7.9, (2, 128)) * 16) / 16
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_pool(model_path)
        d = design(tmp, model_path, "today")
        assert "int main(" in open(os.path.join(d, "Cpp", "Testbench_vitis_hls.cpp")).read()
        both, left = simulate(d, images, 0, os.path.join(tmp, "b2"))
        alone = [simulate(d, img, 1, os.path.join(tmp, f"b{i}"))[0][0] for i, img in enumerate(images)]
        assert left == 0 and len(both[0]) == 10, (left, both)
        assert both == alone and both[0] != both[1], (both, alone)


if __name__ == "__main__":
    test_two_images()
    print("PASS")
