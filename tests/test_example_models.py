"""Whole-network check of real models: the generated design computes what QONNX computes.

For every .onnx in Mnist_Training/ (or in the folder named by QONNX2MDC_MODELS), in today's (folded) design
and in the parallel design (backend(..., parallel=True)):
- the frontend and backend run without error;
- every CAL port has the width of its HLS stream (port_mismatches of test_cal_sizes);
- the generated whole-network testbench (netsim) runs one random image, leaves no word on any stream, and
  its output agrees with the QONNX executor on the original model within TOLERANCE.

The models are not part of the repository; without them the test prints SKIP. The input is taken as NHWC
when the model input is NHWC (Keras exports, as the MNIST models are), and the output of a 4D model is
compared in HWC order, the order of the hardware stream.

Run: python tests/test_example_models.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from netsim import VITIS_INCLUDE, simulate
from test_cal_sizes import port_mismatches

MODELS = os.environ.get("QONNX2MDC_MODELS", os.path.join(os.path.dirname(__file__), "..", "Mnist_Training"))
# largest |hardware - QONNX| accepted: the fixed-point types round each layer (the MNIST models reach one
# output step of 1/32)
TOLERANCE = 0.05


def reference(path, x):
    """Output of the QONNX executor on the original model, flat, in the order of the hardware stream."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.core.onnx_exec import execute_onnx
    from qonnx.transformation.infer_shapes import InferShapes
    model = ModelWrapper(path)
    # some exports declare wrong intermediate shapes (NHWC for NCHW tensors): infer them again
    model.graph.ClearField("value_info")
    model.graph.output[0].type.tensor_type.ClearField("shape")
    model = model.transform(InferShapes())
    out = np.asarray(execute_onnx(model, {model.graph.input[0].name: x})[model.graph.output[0].name])
    return (out.transpose(0, 2, 3, 1) if out.ndim == 4 else out).ravel()


def hardware_values(example_output, words):
    """Output words (hex) as numbers, with the type of the last layer in json.json."""
    with open(os.path.join(example_output, "json.json")) as f:
        types = json.load(f)
    last = types[list(types)[-1]]
    bits, integer = last["OUTPUT"]
    v = np.array([int(w, 16) for w in words], dtype=np.int64)
    if last["DATATYPE"] != "ap_ufixed":
        v = np.where(v >= 1 << (bits - 1), v - (1 << bits), v)
    return v / 2.0 ** (bits - integer)


def check_model(path, parallel):
    from backend import backend
    from frontend import frontend
    from qonnx.core.modelwrapper import ModelWrapper
    shape = ModelWrapper(path).get_tensor_shape(ModelWrapper(path).graph.input[0].name)
    x = np.random.default_rng(0).uniform(0, 1, shape).astype(np.float32)
    # shortcut: channels last when the last dim is the smallest; a square NHWC input (C = H) is taken as NCHW,
    # read the layout from the graph if such a model is added
    nhwc = len(shape) == 4 and shape[3] < shape[1]
    values = x.ravel() if nhwc or len(shape) != 4 else x.transpose(0, 2, 3, 1).ravel()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        backend(out, frontend(path, out), parallel=parallel)
        d = os.path.join(out, "example_output")
        assert port_mismatches(d) == [], port_mismatches(d)
        words, left = simulate(d, values, 1, os.path.join(tmp, "build"))
        got = hardware_values(d, words[0])
    ref = reference(path, x)
    assert left == 0, f"{left} words left on the streams"
    assert got.shape == ref.shape, (got.shape, ref.shape)
    err = np.abs(got - ref).max()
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
