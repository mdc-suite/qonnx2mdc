"""A Quant after BatchNorm or Add sets that layer's output precision and output name.

Brevitas QuantIdentity exports as a Quant node after a BatchNorm or a residual Add.
Like a Quant after a Relu, it must become the output type of the layer before it
(json OUTPUT, so the C++ casts to it), and the XDF must connect the layers that read
the Quant to that layer.

Model: x -> Conv_0 -> BatchNormalization_0 -> Quant_0 (8 bit, scale 2^-4)
          -> Conv_1, and Add_0(Quant_0, Conv_1) -> Quant_1 (8 bit, scale 2^-3) -> MaxPool_0

Run: python tests/test_quant_after_bn_add.py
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

    def const(name, value):
        return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)

    def quant(inp, out, scale, name):
        return helper.make_node("Quant", [inp, scale, "zero", "bits8"], [out], name=name,
                                domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")

    def conv(inp, out, w, b, name):
        return helper.make_node("Conv", [inp, w, b], [out], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                strides=[1, 1], group=1, dilations=[1, 1], name=name)

    nodes = [
        conv("x", "c0", "w0", "b0", "Conv_0"),
        helper.make_node("BatchNormalization", ["c0", "gamma", "beta", "mean", "var"], ["bn"],
                         name="BatchNormalization_0"),
        quant("bn", "q0", "scale4", "Quant_0"),
        conv("q0", "c1", "w1", "b1", "Conv_1"),
        helper.make_node("Add", ["q0", "c1"], ["s"], name="Add_0"),
        quant("s", "q1", "scale3", "Quant_1"),
        helper.make_node("MaxPool", ["q1"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    inits = [
        const("w0", rng.standard_normal((4, 3, 3, 3))), const("b0", rng.standard_normal(4)),
        const("w1", rng.standard_normal((4, 4, 3, 3))), const("b1", rng.standard_normal(4)),
        const("gamma", rng.uniform(0.5, 1.5, 4)), const("beta", rng.standard_normal(4)),
        const("mean", rng.standard_normal(4)), const("var", rng.uniform(0.5, 1.5, 4)),
        const("zero", 0.0), const("bits8", 8.0), const("scale4", 2.0 ** -4), const("scale3", 2.0 ** -3),
    ]
    shape = [1, 4, 6, 6]
    graph = helper.make_graph(nodes, "quant_after_bn_add",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, shape)
                                          for t in ("c0", "bn", "q0", "c1", "s", "q1")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def test_quant_after_bn_and_add_sets_output():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        out = os.path.join(tmp, "out", "example_output")
        backend(os.path.join(tmp, "out"), frontend(model_path))

        # precision: 8 bits, integer bits = 8 - fractional bits of the scale
        with open(os.path.join(out, "json.json")) as f:
            sizes = json.load(f)
        assert sizes["BatchNormalization_0"]["OUTPUT"] == [8, 4], sizes["BatchNormalization_0"]
        assert sizes["Add_0"]["OUTPUT"] == [8, 5], sizes["Add_0"]

        # the C++ output types (the cast) and the CAL output port widths follow the json
        types = open(os.path.join(out, "Cpp", "my_types.h")).read()
        assert re.search(r"ap_fixed< ?8, ?4,[^;]*ACT_b0;", types), types
        assert re.search(r"ap_fixed< ?8, ?5,[^;]*ACT_a0;", types), types
        for layer in ("BatchNormalization_0", "Add_0"):
            cal = open(os.path.join(out, "CAL", layer + ".cal")).read()
            assert re.search(r"int\(size=8\) output_0", cal), cal

        # connections: every source exists, and the Quant readers are wired to BN and Add
        xdf = open([os.path.join(out, "CAL", f) for f in os.listdir(os.path.join(out, "CAL"))
                    if f.endswith(".xdf")][0]).read()
        connections = re.findall(r'<Connection dst="([^"]*)" dst-port="([^"]*)" src="([^"]*)"', xdf)
        assert not [c for c in connections if c[2] == "None"], connections
        sources = {(dst, port): src for dst, port, src in connections}
        assert sources[("line_buffer_Conv_1", "input_0")] == "BatchNormalization_0", sources
        assert sorted([sources[("Add_0", "input_0")], sources[("Add_0", "input_1")]]) == \
            ["BatchNormalization_0", "pe_Conv_1"], sources
        assert sources[("line_buffer_mp_0", "input_0")] == "Add_0", sources


if __name__ == "__main__":
    test_quant_after_bn_and_add_sets_output()
    print("PASS")
