"""A classifier ending with GlobalAveragePool -> 1x1 Conv -> Flatten must generate.

MobileNetV2-style heads end with a Flatten. RemoveFlatten deletes it and gives its
output name to the Conv, which must keep the 4D shape [1, C, 1, 1]: the Conv writer
reads (channels, height, width) from it.

Run: python tests/test_flatten_last.py
"""
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def build_model(path):
    """GlobalAveragePool_0 -> Conv_0 (1x1, 4 -> 10 classes) -> Flatten, saved to `path`."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((10, 4, 1, 1)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.standard_normal(10).astype(np.float32), "b")
    nodes = [
        helper.make_node("GlobalAveragePool", ["x"], ["g"], name="GlobalAveragePool_0"),
        helper.make_node("Conv", ["g", "w", "b"], ["y"], kernel_shape=[1, 1], pads=[0, 0, 0, 0],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Flatten", ["y"], ["o"], axis=1, name="Flatten_0"),
    ]
    graph = helper.make_graph(nodes, "flatten_last",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 10])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(onnx.shape_inference.infer_shapes(model), path)


def test_flatten_as_last_node_keeps_4d_conv_output():
    from backend import backend
    from frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        model = frontend(model_path)
        conv = [n for n in model.graph.node if n.op_type == "Conv"][0]
        assert model.get_tensor_shape(conv.output[0]) == [1, 10, 1, 1], model.get_tensor_shape(conv.output[0])

        backend(os.path.join(tmp, "out"), model)
        sizes = os.path.join(tmp, "out", "example_output", "Cpp", "Conv_0", "layer_sizes_Conv_0.h")
        assert os.path.isfile(sizes)


if __name__ == "__main__":
    test_flatten_as_last_node_keeps_4d_conv_output()
    print("PASS")
