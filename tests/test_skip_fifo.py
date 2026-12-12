"""skip_fifo_depths: the skip input of a residual Add gets a FIFO deep enough for the branch."""
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qonnx2mdc.perf_model import skip_fifo_depths


def residual(c=4, hw=8):
    """x -> Conv 3x3 pad 1 -> Relu -> Add(x, .) and y -> Relu -> Add(., z): only the first Add is a residual."""
    w = numpy_helper.from_array(np.zeros((c, c, 3, 3), np.float32), "w")
    vi = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, hw, hw])
    nodes = [helper.make_node("Conv", ["x", "w"], ["c"], "Conv_0", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
             helper.make_node("Relu", ["c"], ["r"], "Relu_0"),
             helper.make_node("Add", ["x", "r"], ["a"], "Add_0"),
             helper.make_node("Relu", ["a"], ["s"], "Relu_1"),
             helper.make_node("Add", ["s", "z"], ["o"], "Add_1")]
    g = helper.make_graph(nodes, "g", [vi("x"), vi("z")], [vi("o")], [w],
                          value_info=[vi(t) for t in ("c", "r", "a", "s")])
    return ModelWrapper(helper.make_model(g))


def test_depths():
    # branch: Conv_0 holds 3 padded rows (3 * 10 pixels) + Conv_0 and Relu_0 one pixel each = 32 pixels,
    # times 4 channels = 128 values; Add_1 has no input that branches
    assert skip_fifo_depths(residual()) == {("Add_0", "x"): 128}
    # small branches keep the MDC default of 64
    assert skip_fifo_depths(residual(c=1)) == {("Add_0", "x"): 64}


if __name__ == "__main__":
    test_depths()
    print("PASS")
