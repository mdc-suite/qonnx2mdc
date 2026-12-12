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
                              [numpy_helper.from_array(np.asarray(v, dtype=np.int64 if np.asarray(v).dtype.kind == "i"
                                                                         else np.float32), n)
                               for n, v in inits.items()])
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
    from qonnx2mdc.transformations.remove_identity import RemoveIdentityOperations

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
    from qonnx2mdc.transformations.remove_identity import RemoveIdentityOperations

    inits = {"w0": np.random.default_rng(2).standard_normal((2, 2, 1, 1))}
    nodes = [conv("Conv_0", "x", "y", "w0"), helper.make_node("Identity", ["y"], ["o"], name="Identity_0")]
    model = make_model(nodes, inits, (1, 2, 4, 4))
    after = make_model(nodes, inits, (1, 2, 4, 4)).transform(RemoveIdentityOperations())
    assert [n.op_type for n in after.graph.node] == ["Conv"] and same_output(model, after)


def test_fold_two_conv_bias_adds():
    """Conv_0 (no bias) -> Add const -> Conv_1 (with bias) -> Add const. Both Adds fold, the Convs
    keep their names and order, and Conv_1 keeps its own bias plus the constant."""
    from qonnx2mdc.transformations.foldaddintoconv import FoldAddIntoConv

    rng = np.random.default_rng(3)
    inits = {"w0": rng.standard_normal((2, 2, 1, 1)), "w1": rng.standard_normal((2, 2, 1, 1)),
             "b1": rng.standard_normal(2), "c0": rng.standard_normal((1, 2, 1, 1)), "c1": rng.standard_normal((1, 2, 1, 1))}
    nodes = [conv("Conv_0", "x", "y0", "w0"),
             helper.make_node("Add", ["y0", "c0"], ["a0"], name="Add_0"),
             helper.make_node("Conv", ["a0", "w1", "b1"], ["y1"], kernel_shape=[1, 1], name="Conv_1"),
             helper.make_node("Add", ["c1", "y1"], ["o"], name="Add_1")]       # constant on the first port
    model = make_model(nodes, inits, (1, 2, 4, 4))
    after = make_model(nodes, inits, (1, 2, 4, 4)).transform(FoldAddIntoConv())
    assert [n.name for n in after.graph.node] == ["Conv_0", "Conv_1"], [n.name for n in after.graph.node]
    assert same_output(model, after)


def test_matmul_add_to_gemm():
    """MatMul_0 -> Add_0 (constant on the first port) becomes a Gemm; MatMul_1 -> Add_1, whose other
    input is the Gemm output (a residual sum), is not a bias and stays as it is."""
    from qonnx2mdc.transformations.matmul_to_gemm import MatMul_to_Gemm

    rng = np.random.default_rng(4)
    inits = {"w0": rng.standard_normal((4, 4)), "w1": rng.standard_normal((4, 4)), "c0": rng.standard_normal(4)}
    nodes = [helper.make_node("MatMul", ["x", "w0"], ["m0"], name="MatMul_0"),
             helper.make_node("Add", ["c0", "m0"], ["y"], name="Add_0"),
             helper.make_node("MatMul", ["y", "w1"], ["m1"], name="MatMul_1"),
             helper.make_node("Add", ["m1", "y"], ["o"], name="Add_1")]
    model = make_model(nodes, inits, (1, 4), in_shape=(1, 4))
    after = make_model(nodes, inits, (1, 4), in_shape=(1, 4)).transform(MatMul_to_Gemm())
    assert [n.op_type for n in after.graph.node] == ["Gemm", "MatMul", "Add"], [n.op_type for n in after.graph.node]
    assert same_output(model, after, in_shape=(1, 4))


def test_reshape_on_second_port():
    """Reshape_0 (of the network input) feeds input 1 of Add_0; input 0 is Conv_0."""
    from qonnx2mdc.transformations.remove_reshape import RemoveReshape

    inits = {"w0": np.random.default_rng(5).standard_normal((2, 2, 1, 1)), "shape": np.array([1, 2, 4, 4])}
    nodes = [conv("Conv_0", "x", "z", "w0"),
             helper.make_node("Reshape", ["x", "shape"], ["r"], name="Reshape_0"),
             helper.make_node("Add", ["z", "r"], ["o"], name="Add_0")]
    model = make_model(nodes, inits, (1, 2, 4, 4))
    after = make_model(nodes, inits, (1, 2, 4, 4)).transform(RemoveReshape())
    assert [n.op_type for n in after.graph.node] == ["Conv", "Add"]
    assert same_output(model, after)


def test_set4d_maxpool_shape():
    """MaxPool 2x2, stride 2, pads 1 on a 6x6 input: (6 + 2 - 2) // 2 + 1 = 4 (pads were ignored: 3).
    A second MaxPool with no strides attribute (stride 1): 4 - 2 + 1 = 3 (was skipped)."""
    from qonnx2mdc.transformations.set_4d_shape import Set4D

    nodes = [helper.make_node("MaxPool", ["x"], ["p"], kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1],
                              name="MaxPool_0"),
             helper.make_node("MaxPool", ["p"], ["o"], kernel_shape=[2, 2], name="MaxPool_1")]
    after = make_model(nodes, {}, (1, 2, 3, 3), in_shape=(1, 2, 6, 6))
    after.set_tensor_shape("p", [1, 2, 6, 6])            # wrong on purpose: Set4D must recompute both
    after.set_tensor_shape("o", [1, 2, 6, 6])
    after = after.transform(Set4D())
    assert after.get_tensor_shape("p") == [1, 2, 4, 4], after.get_tensor_shape("p")
    assert after.get_tensor_shape("o") == [1, 2, 3, 3], after.get_tensor_shape("o")


if __name__ == "__main__":
    test_set4d_maxpool_shape()
    test_reshape_on_second_port()
    test_fold_two_conv_bias_adds()
    test_matmul_add_to_gemm()
    test_identity_with_two_readers_and_second_port()
    test_identity_as_last_node()
    print("PASS")
