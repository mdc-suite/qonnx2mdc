"""A Quant on the network input is folded into the input type.

Brevitas QuantIdentity on the input exports as a Quant that reads the graph input.
The frontend removes it and gives its fixed-point type to the input, so the host
sends data already quantised: the input stream, the json and ACT_in get that width.

Model: x -> Quant_0 (8 bit, scale 2^-4) -> Conv_0 -> MaxPool_0

Run: python tests/test_input_quant.py
"""
import json
import os
import re
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def build_model(path):
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w", rng.standard_normal((4, 3, 3, 3))), ("b", rng.standard_normal(4)),
              ("scale", 2.0 ** -4), ("zero", 0.0), ("bits8", 8.0))]
    nodes = [
        helper.make_node("Quant", ["x", "scale", "zero", "bits8"], ["q"], name="Quant_0",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Conv", ["q", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("MaxPool", ["y"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    graph = helper.make_graph(nodes, "input_quant",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 3, 6, 6]),
                                          helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def test_input_quant_is_folded_into_input_type():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        model = frontend(model_path)

        # the Quant is gone and its type moved to the graph input
        inp = model.graph.input[0].name
        assert [n.name for n in model.graph.node if inp in n.input] == ["Conv_0"]
        assert str(model.get_tensor_datatype(inp)) == "FIXED<8,4>", model.get_tensor_datatype(inp)

        backend(os.path.join(tmp, "out"), model)
        out = os.path.join(tmp, "out", "example_output")
        with open(os.path.join(out, "json.json")) as f:
            sizes = json.load(f)
        assert [v["INPUT"] for v in sizes.values() if v["OP_TYPE"] == "Input"] == [[8, 4]], sizes
        assert sizes["Conv_0"]["INPUT"] == [8, 4], sizes["Conv_0"]

        types = open(os.path.join(out, "Cpp", "my_types.h")).read()
        assert re.search(r"ap_fixed< ?8, ?4,[^;]*ACT_in;", types), types

        cal = os.path.join(out, "CAL")
        xdf = open(os.path.join(cal, [f for f in os.listdir(cal) if f.endswith(".xdf")][0])).read()
        assert 'dst="line_buffer_Conv_0" dst-port="input_0" src=""' in xdf, xdf


if __name__ == "__main__":
    test_input_quant_is_folded_into_input_type()
    print("PASS")
