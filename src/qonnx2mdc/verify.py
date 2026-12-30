# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
"""Check a generated design against the QONNX model it came from.

    qonnx2mdc-verify MODEL.onnx OUTPUT_DIR [--images N] [--inputs x.npy [--labels y.npy]] [--tolerance T]

OUTPUT_DIR is the folder given to qonnx2mdc. The whole-network C++ testbench that the backend writes
(Cpp/Testbench_vitis_hls.cpp: the actors wired as in the XDF, raw bits between them as in the FIFOs) is built
with make and g++ and run on N inputs, random in [0, 1) or the rows of x.npy (each in the layout of the model
input). The same inputs go through the QONNX executor on MODEL.onnx. The script prints the largest difference,
the share of inputs with the same argmax, and the words left on the streams, which must be 0 (a word left over
would become the start of the next input in hardware). Exit status 1 if a word is left or the largest
difference is above the tolerance, a fraction of the largest |QONNX output| (default 2 %). With --labels (the class of each row of x.npy) it also prints the top-1 accuracy of the
hardware and of QONNX.

Needs g++, make and the Vitis HLS headers: VITIS_INCLUDE=<Vitis_HLS>/include, or Vitis' settings64.sh
(XILINX_HLS).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

# Vitis HLS headers (ap_fixed.h, hls_stream.h): $VITIS_INCLUDE, else $XILINX_HLS/include
VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE") or (
    os.path.join(os.environ["XILINX_HLS"], "include") if os.environ.get("XILINX_HLS") else "")


def simulate(example_output, values, images, build):
    """Run `images` copies of `values` (a flat HWC list), or the rows of a 2D `values` (one image each, then
    `images` is ignored), through the design in `example_output`.
    Returns (output hex words per image, words left on the streams at the end)."""
    rows = [values] * images if np.ndim(values) == 1 else list(values)
    cpp = os.path.join(example_output, "Cpp")
    build = os.path.abspath(build)
    r = subprocess.run(["make", "-C", cpp, f"-j{os.cpu_count()}", "HLS_INCLUDE=" + VITIS_INCLUDE, "BUILD=" + build],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    x = os.path.join(build, "x.txt")
    with open(x, "w") as f:
        for row in rows:
            f.write("\n".join(repr(float(v)) for v in row) + "\n")
    lines = subprocess.run([os.path.join(build, "testbench"), x, str(len(rows)), str(len(rows[0]))],
                           capture_output=True, text=True).stdout.splitlines()
    outs, cur = [], []
    for l in lines:
        if l == "image":
            outs.append(cur)
            cur = []
        elif l.startswith("left"):
            return outs, int(l.split()[1])
        elif not l.startswith("INFO"):
            cur.append(l.split()[0])
    raise AssertionError("simulation did not finish: " + "\n".join(lines[-5:]))


def output_values(example_output, words):
    """Output words (hex) as numbers, with the fixed-point type of the last layer in json.json."""
    with open(os.path.join(example_output, "json.json")) as f:
        types = json.load(f)
    last = types[list(types)[-1]]
    bits, integer = last["OUTPUT"]
    v = np.array([int(w, 16) for w in words], dtype=np.int64)
    if last["DATATYPE"] != "ap_ufixed":
        v = np.where(v >= 1 << (bits - 1), v - (1 << bits), v)
    return v / 2.0 ** (bits - integer)


def input_is_nhwc(model, generated):
    """True when the model input is NHWC: the frontend removes the Transpose of such a model, and the
    generated model (new_qonnx_model.onnx, always NCHW) then has a different input shape."""
    shape = model.get_tensor_shape(model.graph.input[0].name)
    if len(shape) != 4:
        return False
    if shape != generated.get_tensor_shape(generated.graph.input[0].name):
        return True
    # same shape (C = H = W): NHWC only if the input goes through a Transpose to NCHW
    return any(n.op_type == "Transpose" and list(n.attribute[0].ints) == [0, 3, 1, 2] for n in model.graph.node)


def reference(model, x):
    """Output of the QONNX executor for input x, flat, in the order of the hardware stream (HWC for 4D)."""
    from qonnx.core.onnx_exec import execute_onnx
    out = np.asarray(execute_onnx(model, {model.graph.input[0].name: x})[model.graph.output[0].name])
    return (out.transpose(0, 2, 3, 1) if out.ndim == 4 else out).ravel()


def load_model(path):
    """The model with its shapes inferred again (some exports declare NHWC shapes for NCHW tensors)."""
    from qonnx.core.modelwrapper import ModelWrapper
    from qonnx.transformation.infer_shapes import InferShapes
    model = ModelWrapper(path)
    model.graph.ClearField("value_info")
    model.graph.output[0].type.tensor_type.ClearField("shape")
    # qonnx < 1.0 executes each node with the first opset listed. The newer PyTorch exporter lists a custom
    # domain (version 2) first, so put the standard ONNX opset there
    opsets = sorted(model.model.opset_import, key=lambda o: o.domain not in ("", "ai.onnx"))
    opsets = [(o.domain, o.version) for o in opsets]
    del model.model.opset_import[:]
    for domain, version in opsets:
        model.model.opset_import.add(domain=domain, version=version)
    return model.transform(InferShapes())


def verify(model_path, output_dir, inputs):
    """Run `inputs` (array of model inputs, first axis = image) through the design and through QONNX.
    Returns (hardware outputs, QONNX outputs, words left), outputs as arrays of shape (images, values)."""
    from qonnx.core.modelwrapper import ModelWrapper
    model = load_model(model_path)
    nhwc = input_is_nhwc(model, ModelWrapper(os.path.join(output_dir, "new_qonnx_model.onnx")))
    flat = [x.ravel() if nhwc or x.ndim != 3 else x.transpose(1, 2, 0).ravel() for x in inputs]
    example_output = os.path.join(output_dir, "example_output")
    with tempfile.TemporaryDirectory() as build:
        words, left = simulate(example_output, np.array(flat), 0, build)
    hw = np.array([output_values(example_output, w) for w in words])
    ref = np.array([reference(model, x[None].astype(np.float32)) for x in inputs])
    return hw, ref, left


def main():
    parser = argparse.ArgumentParser(description="Check a generated design against its QONNX model.")
    parser.add_argument("model", help="the QONNX model given to qonnx2mdc")
    parser.add_argument("output_dir", help="the output folder given to qonnx2mdc")
    parser.add_argument("--images", type=int, default=8, help="random inputs to run (default 8)")
    parser.add_argument("--inputs", help=".npy file of model inputs, first axis = image (instead of random ones)")
    parser.add_argument("--labels", help=".npy file of the class of each input (with --inputs): prints top-1 accuracy")
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="largest accepted |hardware - QONNX|, as a fraction of the largest |QONNX output| "
                             "(default 0.02)")
    args = parser.parse_args()
    if not os.path.isdir(VITIS_INCLUDE):
        sys.exit("Vitis HLS headers not found: set VITIS_INCLUDE=<Vitis_HLS>/include")
    if args.inputs:
        inputs = np.load(args.inputs)
    else:
        model = load_model(args.model)
        shape = model.get_tensor_shape(model.graph.input[0].name)[1:]
        inputs = np.random.default_rng(0).uniform(0, 1, [args.images] + shape).astype(np.float32)
    hw, ref, left = verify(args.model, args.output_dir, inputs)
    err = np.abs(hw - ref).max()
    rel = err / max(np.abs(ref).max(), 1e-9)
    same = np.mean(hw.argmax(axis=1) == ref.argmax(axis=1))
    print(f"inputs: {len(inputs)}  max |hardware - QONNX|: {err:.5f} ({rel:.2%} of the output range)  "
          f"same argmax: {same:.1%}  words left: {left}")
    if args.labels:
        labels = np.load(args.labels)
        print(f"top-1 accuracy: hardware {np.mean(hw.argmax(axis=1) == labels):.1%}, "
              f"QONNX {np.mean(ref.argmax(axis=1) == labels):.1%}")
    sys.exit(0 if left == 0 and rel <= args.tolerance else 1)


if __name__ == "__main__":
    main()
