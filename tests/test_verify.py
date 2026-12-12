"""qonnx2mdc.verify (the qonnx2mdc-verify command): the generated design against the QONNX executor, from Python and from the command line.

Model: the synthetic pool model of test_parallel_backend (NCHW input, Conv, BN, Relu, MaxPool, Conv, Gemm,
Sigmoid). verify() must find no word left and a difference below the tolerance, and the command line must
exit with 0; a tolerance of 0 must make it exit with 1 (the fixed-point output is not exactly the float one).

Run: python tests/test_verify.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_parallel_backend import build_pool
from qonnx2mdc.verify import VITIS_INCLUDE, verify

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
# the subprocesses import the package from src/, as the tests do (an installed copy would also do)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")


def test_verify_nchw_model():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build_pool(model)
        out = os.path.join(tmp, "out")
        backend(out, frontend(model, out))
        x = np.random.default_rng(0).uniform(0, 1, (3, 2, 8, 8)).astype(np.float32)
        hw, ref, left = verify(model, out, x)
        assert left == 0 and hw.shape == ref.shape == (3, 10), (left, hw.shape, ref.shape)
        assert np.abs(hw - ref).max() <= 0.05, np.abs(hw - ref).max()
        cli = [sys.executable, "-m", "qonnx2mdc.verify", model, out, "--images", "2"]
        assert subprocess.run(cli, capture_output=True).returncode == 0
        assert subprocess.run(cli + ["--tolerance", "0"], capture_output=True).returncode == 1


if __name__ == "__main__":
    test_verify_nchw_model()
    print("done")
