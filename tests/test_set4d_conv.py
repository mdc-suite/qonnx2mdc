"""A Conv whose output a removed Reshape made 2D gets its 4D shape back (Set4D).

Brevitas exports the classifier of a CNN as a 1x1 Conv followed by a Reshape to [1, classes]. RemoveReshape
gives the Conv the [1, classes] output, and the Conv writer needs (N, C, H, W). Checked: 1x1 Conv on 1x1
spatial (classifier), 3x3 stride 2 with padding; a Conv that already has a 4D output keeps it.

Run: python tests/test_set4d_conv.py
"""
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qonnx2mdc.transformations.remove_reshape import RemoveReshape
from qonnx2mdc.transformations.set_4d_shape import Set4D


def model(ci, co, hw, k, stride, pad, out_hw):
    w = numpy_helper.from_array(np.ones((co, ci, k, k), dtype=np.float32), "w")
    shape = numpy_helper.from_array(np.array([1, -1], dtype=np.int64), "shape")
    nodes = [helper.make_node("Conv", ["x", "w"], ["c"], name="Conv_0", kernel_shape=[k, k], strides=[stride] * 2,
                              pads=[pad] * 4),
             helper.make_node("Reshape", ["c", "shape"], ["y"], name="Reshape_0")]
    flat = co * out_hw * out_hw
    graph = helper.make_graph(nodes, "m", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, ci, hw, hw])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, flat])], [w, shape],
                              value_info=[helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, co, out_hw, out_hw])])
    return ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))


def test_conv_output_back_to_4d():
    for ci, co, hw, k, stride, pad, out_hw in [(8, 10, 1, 1, 1, 0, 1), (3, 4, 9, 3, 2, 1, 5)]:
        m = model(ci, co, hw, k, stride, pad, out_hw).transform(RemoveReshape())
        conv = m.graph.node[0]
        assert len(m.get_tensor_shape(conv.output[0])) == 2       # what RemoveReshape leaves
        m = m.transform(Set4D())
        assert m.get_tensor_shape(conv.output[0]) == [1, co, out_hw, out_hw], m.get_tensor_shape(conv.output[0])


def test_4d_conv_output_kept():
    m = model(3, 4, 9, 3, 2, 1, 5).transform(Set4D())
    assert m.get_tensor_shape("c") == [1, 4, 5, 5]


if __name__ == "__main__":
    test_conv_output_back_to_4d()
    test_4d_conv_output_kept()
    print("PASS")
