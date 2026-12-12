"""A Gemm after a flattened NCHW feature map gets its weights in the order of the hardware stream (issue T7).

The hardware streams a feature map pixel by pixel, channels fastest (HWC). An NCHW model (PyTorch, Brevitas)
flattens in CHW order, so without reordering the Gemm multiplied each input by the weight of another one and
the output was wrong (max error 1.0 after the Sigmoid of the pool model). FlattenWeightsToHWC permutes the
weight rows. Keras models flatten after a Transpose to NHWC and are not changed (tests/test_example_models.py).

Models (NCHW, 8 channels of 4x4 before the flatten):
  pool: the pool model of test_parallel_backend, Conv_1 -> Flatten -> MatMul + Add -> Sigmoid
  reshape: the same with Reshape to [1, 128] and a Gemm with transB = 1 (the PyTorch Linear export)
Check: the generated design (today's and parallel) against the QONNX executor, through qonnx2mdc.verify.

Run: python tests/test_flatten_order.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_parallel_backend import build_pool
from qonnx2mdc.verify import VITIS_INCLUDE, verify


def build_reshape_gemm(path):
    """The pool model with Flatten -> MatMul + Add replaced by Reshape -> Gemm(transB = 1)."""
    build_pool(path)
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    w = numpy_helper.to_array(inits["w2"])                        # [128, 10]
    inits["w2"].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(w.T), "w2"))
    g.initializer.append(numpy_helper.from_array(np.array([1, 128], dtype=np.int64), "flat_shape"))
    nodes = []
    for n in g.node:
        if n.op_type == "Flatten":
            nodes.append(helper.make_node("Reshape", [n.input[0], "flat_shape"], n.output, name="Reshape_0"))
        elif n.op_type == "MatMul":
            nodes.append(helper.make_node("Gemm", [n.input[0], n.input[1], "b2"], ["l"], name="Gemm_0", transB=1))
        elif n.op_type == "Add":
            continue
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    for v in g.value_info:
        if v.name == "q2":
            v.CopyFrom(helper.make_tensor_value_info("q2", onnx.TensorProto.FLOAT, [10, 128]))
    onnx.save(m, path)


def check(build):
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    x = np.random.default_rng(0).uniform(0, 1, (4, 2, 8, 8)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build(model)
        for parallel in (None, True):
            out = os.path.join(tmp, f"out_{parallel}")
            backend(out, frontend(model, out), parallel=parallel)
            hw, ref, left = verify(model, out, x)
            assert left == 0, left
            err = np.abs(hw - ref).max()
            assert err <= 0.05, (build.__name__, parallel, err)


def test_flatten_matmul():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    check(build_pool)


def test_reshape_gemm_trans_b():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    check(build_reshape_gemm)


if __name__ == "__main__":
    test_flatten_matmul()
    test_reshape_gemm_trans_b()
    print("done")
