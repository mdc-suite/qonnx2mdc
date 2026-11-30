"""Frontend graph passes must keep the graph computing the same values.

Each test builds a small float graph, runs one pass, and compares the outputs of the
original and of the transformed graph with qonnx execute_onnx.

Run: python tests/test_graph_passes.py
"""
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx


def make_model(nodes, inits, out_shape, in_shape=(1, 2, 4, 4)):
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(in_shape))],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, list(out_shape))],
                              [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in inits.items()])
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
    from qonnx.transformation.infer_shapes import InferShapes
    return model.transform(InferShapes())


def same_output(before, after, in_shape=(1, 2, 4, 4)):
    x = np.random.default_rng(0).standard_normal(in_shape).astype(np.float32)
    a = execute_onnx(before, {"x": x})["o"]
    b = execute_onnx(after, {"x": x})["o"]
    return a.shape == b.shape and np.allclose(a, b)


def conv(name, inp, out, w):
    return helper.make_node("Conv", [inp, w], [out], kernel_shape=[1, 1], name=name)


def test_identity_with_two_readers_and_second_port():
    """Conv_0 -> Identity_0 -> (Conv_1, and input 1 of Add_0); Add_0 = Conv_1 + Identity output."""
    from transformations.remove_identity import RemoveIdentityOperations

    rng = np.random.default_rng(1)
    inits = {"w0": rng.standard_normal((2, 2, 1, 1)), "w1": rng.standard_normal((2, 2, 1, 1))}
    nodes = [conv("Conv_0", "x", "y", "w0"),
             helper.make_node("Identity", ["y"], ["yi"], name="Identity_0"),
             conv("Conv_1", "yi", "z", "w1"),
             helper.make_node("Add", ["z", "yi"], ["o"], name="Add_0")]
    model = make_model(nodes, inits, (1, 2, 4, 4))
    after = make_model(nodes, inits, (1, 2, 4, 4)).transform(RemoveIdentityOperations())
    assert not [n for n in after.graph.node if n.op_type == "Identity"]
    assert same_output(model, after)


def test_identity_as_last_node():
    """Conv_0 -> Identity_0 -> network output: Conv_0 now writes the network output."""
    from transformations.remove_identity import RemoveIdentityOperations

    inits = {"w0": np.random.default_rng(2).standard_normal((2, 2, 1, 1))}
    nodes = [conv("Conv_0", "x", "y", "w0"), helper.make_node("Identity", ["y"], ["o"], name="Identity_0")]
    model = make_model(nodes, inits, (1, 2, 4, 4))
    after = make_model(nodes, inits, (1, 2, 4, 4)).transform(RemoveIdentityOperations())
    assert [n.op_type for n in after.graph.node] == ["Conv"] and same_output(model, after)


if __name__ == "__main__":
    test_identity_with_two_readers_and_second_port()
    test_identity_as_last_node()
    print("PASS")
