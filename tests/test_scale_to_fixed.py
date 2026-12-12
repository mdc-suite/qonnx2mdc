"""Brevitas float scales are mapped to ap_fixed types that cover the whole Quant range.

A Quant stores a value as an integer code times a float scale. The hardware uses
ap_fixed, whose step is a power of two, so the frontend picks the power of two at or
above the scale: the range always fits, and at most one bit of resolution is lost.
Weights are put on that grid by value (round(w / step) * step), not by reusing the code.
An unsigned Quant (e.g. after ReLU6) gets one more bit, because ap_fixed is signed.

Run: python tests/test_scale_to_fixed.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

WEIGHT_SCALE = 0.002618     # not a power of two: the step becomes 2^-8
RELU6_SCALE = 6 / 255       # unsigned 8 bit up to 6: the step becomes 2^-5


def test_fixed_point_type_covers_quant_range():
    from qonnx2mdc.transformations.inttofixed_quant import fixed_point_type

    cases = [  # scale, bits, signed, expected type
        (RELU6_SCALE, 8, False, "FIXED<9,4>"),   # 0 .. 6 needs 4 integer bits plus the sign
        (0.04251, 8, True, "FIXED<8,4>"),        # -5.4 .. 5.4
        (2.0 ** -5, 8, True, "FIXED<8,3>"),      # a power of two maps exactly
        (2.0 ** -6, 4, True, "FIXED<4,-2>"),     # small scale, few bits: step stays 2^-6
    ]
    for scale, bits, signed, expected in cases:
        dtype, frac = fixed_point_type(scale, bits, signed)
        assert str(dtype) == expected, (scale, signed, str(dtype))
        largest_code = 2 ** bits - 1 if not signed else 2 ** (bits - 1) - 1
        assert largest_code * scale <= dtype.max(), (scale, dtype.max())


def build_model(path):
    """Conv_0 with Quant weights (float scale) -> Relu_0 -> unsigned Quant (ReLU6-like)
    -> Conv_1 with Quant weights (scale 2^-6) -> MaxPool_0."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w", rng.uniform(-0.3, 0.3, (4, 3, 3, 3))), ("b", np.zeros(4)),
              ("w1", rng.uniform(-1, 1, (4, 4, 3, 3))), ("w1scale", 2.0 ** -6),
              ("b1", rng.uniform(-8, 8, 4)), ("b1scale", 2.0 ** -3),
              ("wscale", WEIGHT_SCALE), ("ascale", RELU6_SCALE), ("zero", 0.0), ("bits8", 8.0))]
    nodes = [
        helper.make_node("Quant", ["w", "wscale", "zero", "bits8"], ["Quant_0_out0"], name="Quant_0",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Conv", ["x", "Quant_0_out0", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Relu", ["y"], ["r"], name="Relu_0"),
        helper.make_node("Quant", ["r", "ascale", "zero", "bits8"], ["rq"], name="Quant_1",
                         domain="qonnx.custom_op.general", signed=0, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Quant", ["w1", "w1scale", "zero", "bits8"], ["Quant_2_out0"], name="Quant_2",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Quant", ["b1", "b1scale", "zero", "bits8"], ["Quant_3_out0"], name="Quant_3",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Conv", ["rq", "Quant_2_out0", "Quant_3_out0"], ["y1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_1"),
        helper.make_node("MaxPool", ["y1"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0"),
    ]
    graph = helper.make_graph(nodes, "scale_to_fixed",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info("Quant_0_out0", TensorProto.FLOAT, [4, 3, 3, 3]),
                                          helper.make_tensor_value_info("Quant_2_out0", TensorProto.FLOAT, [4, 4, 3, 3]),
                                          helper.make_tensor_value_info("Quant_3_out0", TensorProto.FLOAT, [4])] +
                                         [helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y", "r", "rq", "y1")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)
    return numpy_helper.to_array(inits[0])


def test_weights_and_activations_keep_brevitas_values():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        w = build_model(model_path)
        model = frontend(model_path)

        # weights: the Brevitas value q * scale, put on the 2^-8 grid
        brevitas_w = np.clip(np.round(w / WEIGHT_SCALE), -128, 127) * WEIGHT_SCALE
        conv = [n for n in model.graph.node if n.op_type == "Conv"][0]
        hw_w = model.get_initializer(conv.input[1])
        step = 2.0 ** -8
        assert np.abs(hw_w - brevitas_w).max() <= step / 2 + 1e-9, np.abs(hw_w - brevitas_w).max()
        assert np.allclose(hw_w / step, np.round(hw_w / step)), "weights not on the 2^-8 grid"

        # activations: the unsigned ReLU6-like Quant needs 9 bits, 4 of them integer
        backend(os.path.join(tmp, "out"), model)
        with open(os.path.join(tmp, "out", "example_output", "json.json")) as f:
            sizes = json.load(f)
        assert sizes["Relu_0"]["OUTPUT"] == [9, 4], sizes["Relu_0"]
        assert sizes["Conv_0"]["COEFF"] == [8, 0], sizes["Conv_0"]

        # a Conv after an activation Quant: INPUT is that activation, COEFF holds its own
        # weights <8,2> and bias <8,5> together: 5 integer bits, 6 fractional bits
        assert sizes["Conv_1"]["INPUT"] == [9, 4], sizes["Conv_1"]
        assert sizes["Conv_1"]["COEFF"] == [11, 5], sizes["Conv_1"]


if __name__ == "__main__":
    test_fixed_point_type_covers_quant_range()
    test_weights_and_activations_keep_brevitas_values()
    print("PASS")
