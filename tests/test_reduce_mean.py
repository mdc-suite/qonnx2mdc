"""ReduceMean over the spatial axes with keepdims = 1 becomes GlobalAveragePool (ReduceMeanToGAP).

Brevitas exports the global average pool of a CNN as ReduceMean (axes as an input from opset 18).
Checked: axes as attribute (opset 13) and as input (opset 18) are both replaced and the output is unchanged;
a ReduceMean over the channel axis, or with keepdims = 0, is left alone.

Run: python tests/test_reduce_mean.py
"""
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qonnx2mdc.transformations.reduce_mean_to_gap import ReduceMeanToGAP


def model(opset, axes, keepdims=1):
    out_shape = [1, 4, 1, 1] if keepdims else [1, 4]
    if axes == [1]:
        out_shape = [1, 1, 5, 5]
    inits, attrs, inputs = [], {"keepdims": keepdims}, ["x"]
    if opset >= 18:
        inits.append(numpy_helper.from_array(np.array(axes, dtype=np.int64), "axes"))
        inputs.append("axes")
    else:
        attrs["axes"] = axes
    node = helper.make_node("ReduceMean", inputs, ["y"], name="ReduceMean_0", **attrs)
    graph = helper.make_graph([node], "m", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 5, 5])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)], inits)
    return ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)]))


def test_spatial_mean_becomes_gap():
    x = np.random.default_rng(0).uniform(-1, 1, (1, 4, 5, 5)).astype(np.float32)
    for opset, axes in [(13, [2, 3]), (18, [2, 3]), (18, [-1, -2])]:
        m = model(opset, axes)
        ref = execute_onnx(m, {"x": x})["y"]
        m = m.transform(ReduceMeanToGAP())
        assert [n.op_type for n in m.graph.node] == ["GlobalAveragePool"], (opset, axes)
        assert m.graph.node[0].name == "GlobalAveragePool_0"
        assert np.allclose(execute_onnx(m, {"x": x})["y"], ref, atol=1e-6), (opset, axes)


def test_other_means_left_alone():
    for opset, axes, keepdims in [(18, [1], 1), (13, [2, 3], 0)]:
        m = model(opset, axes, keepdims).transform(ReduceMeanToGAP())
        assert [n.op_type for n in m.graph.node] == ["ReduceMean"], (opset, axes, keepdims)


if __name__ == "__main__":
    test_spatial_mean_becomes_gap()
    test_other_means_left_alone()
    print("PASS")
