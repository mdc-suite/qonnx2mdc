"""Whole-network check of real models: the generated design computes what QONNX computes.

For every .onnx in Mnist_Training/ (or in the folder named by QONNX2MDC_MODELS), in today's (folded) design
and in the parallel design (backend(..., parallel=True)):
- the frontend and backend run without error;
- every CAL port has the width of its HLS stream (port_mismatches of test_cal_sizes);
- the generated whole-network testbench runs one random image, leaves no word on any stream, and its
  output agrees with the QONNX executor on the original model within TOLERANCE (qonnx2mdc.verify).

The models are not part of the repository; without them the test prints SKIP.

Run: python tests/test_example_models.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import glob
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_cal_sizes import port_mismatches
from qonnx2mdc.verify import VITIS_INCLUDE, verify

MODELS = os.environ.get("QONNX2MDC_MODELS", os.path.join(os.path.dirname(__file__), "..", "Mnist_Training"))
# largest |hardware - QONNX| accepted: the fixed-point types round each layer (the MNIST models reach one
# output step of 1/32)
TOLERANCE = 0.05


def check_model(path, parallel):
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    from qonnx2mdc.verify import load_model
    model = load_model(path)
    shape = model.get_tensor_shape(model.graph.input[0].name)[1:]
    x = np.random.default_rng(0).uniform(0, 1, [1] + shape).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        backend(out, frontend(path, out), parallel=parallel)
        assert port_mismatches(os.path.join(out, "example_output")) == []
        hw, ref, left = verify(path, out, x)
    assert left == 0, f"{left} words left on the streams"
    assert hw.shape == ref.shape, (hw.shape, ref.shape)
    err = np.abs(hw - ref).max()
    assert err <= TOLERANCE, f"max |hardware - QONNX| = {err}"
    return err


def test_example_models():
    paths = sorted(glob.glob(os.path.join(MODELS, "*.onnx")))
    if not paths:
        print("SKIP: no models in", MODELS)
        return
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    for path in paths:
        for parallel in (None, True):
            err = check_model(path, parallel)
            print(f"ok {os.path.basename(path)} {'parallel' if parallel else 'folded'}: max error {err:.5f}")


if __name__ == "__main__":
    test_example_models()
    print("done")
