"""Quant node variants: BipolarQuant weights, and the Quant attributes the hardware cannot follow.

BipolarQuant has no bit-width input (only x and scale): its values are -scale and +scale.
The frontend used to read the bit width from input[3] for every quantizer, so a
BipolarQuant crashed with an IndexError. Now it gets two signed bits.

An activation Quant runs in hardware with ap_fixed types that round half to even and
saturate at the full range. A FLOOR or CEIL rounding mode, or a narrow range, would give
different values with no warning, so the frontend now refuses them.

Run: python tests/test_quant_nodes.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

BIPOLAR_SCALE = 2.0 ** -1


def build_bipolar_model(path):
    """Conv_0 with BipolarQuant weights -> Relu_0 -> MaxPool_0."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w", rng.uniform(-1, 1, (4, 3, 3, 3))), ("b", np.zeros(4)), ("wscale", BIPOLAR_SCALE))]
    nodes = [
        helper.make_node("BipolarQuant", ["w", "wscale"], ["Quant_0_out0"], name="Quant_0",
                         domain="qonnx.custom_op.general"),
        helper.make_node("Conv", ["x", "Quant_0_out0", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Relu", ["y"], ["r"], name="Relu_0"),
        helper.make_node("MaxPool", ["r"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    graph = helper.make_graph(nodes, "bipolar",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info("Quant_0_out0", TensorProto.FLOAT, [4, 3, 3, 3]),
                                          helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6]),
                                          helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 4, 6, 6])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def test_bipolar_quant_weights():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_bipolar_model(model_path)
        model = frontend(model_path)

        conv = [n for n in model.graph.node if n.op_type == "Conv"][0]
        w = model.get_initializer(conv.input[1])
        assert set(np.unique(w)) == {-BIPOLAR_SCALE, BIPOLAR_SCALE}, np.unique(w)

        backend(os.path.join(tmp, "out"), model)
        with open(os.path.join(tmp, "out", "example_output", "json.json")) as f:
            coeff = json.load(f)["Conv_0"]["COEFF"]
        bits, integer = coeff
        # +-2^-1 is exact in the coefficient type: at least 1 fractional bit and room for +2^-1
        assert bits - integer >= 1 and 2.0 ** (integer - 1) - 2.0 ** (integer - bits) >= BIPOLAR_SCALE, coeff


def build_act_quant_model(path, rounding_mode="ROUND", narrow=0):
    """Conv_0 -> Quant_0 (activation, with the given attributes) -> Relu_0 -> MaxPool_0."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w", np.round(rng.uniform(-1, 1, (4, 3, 3, 3)) * 64) / 64), ("b", np.zeros(4)),
              ("ascale", 2.0 ** -4), ("zero", 0.0), ("bits8", 8.0))]
    nodes = [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Quant", ["y", "ascale", "zero", "bits8"], ["yq"], name="Quant_0",
                         domain="qonnx.custom_op.general", signed=1, narrow=narrow, rounding_mode=rounding_mode),
        helper.make_node("Relu", ["yq"], ["r"], name="Relu_0"),
        helper.make_node("MaxPool", ["r"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    graph = helper.make_graph(nodes, "act_quant",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y", "yq", "r")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def test_activation_quant_attributes():
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_act_quant_model(model_path)
        frontend(model_path)                       # the supported case still works

        for attrs, message in (({"rounding_mode": "FLOOR"}, "rounding_mode FLOOR"),
                               ({"narrow": 1}, "narrow range")):
            build_act_quant_model(model_path, **attrs)
            try:
                frontend(model_path)
            except NotImplementedError as e:
                assert message in str(e), e
            else:
                raise AssertionError(f"{attrs} was accepted")


if __name__ == "__main__":
    test_bipolar_quant_weights()
    test_activation_quant_attributes()
    print("PASS")
