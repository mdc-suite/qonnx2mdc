"""A Conv with narrow weights (4 bits or less) multiplies in LUTs, a wider one in DSPs.

The pe gets `#pragma HLS BIND_OP variable=prod op=mul impl=fabric` only when the weight
type has at most FABRIC_MAX_WEIGHT_BITS bits.

Model: x -> Quant_0 (input, 8 bit) -> Conv_0 (weights Quant_1, 4 or 8 bit) -> output

Run: python tests/test_bind_op.py
"""
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def build_model(path, weight_bits):
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n) for n, v in
             (("w0", rng.uniform(-1, 1, (4, 3, 3, 3))), ("b0", np.zeros(4)), ("s_in", 2.0 ** -4),
              ("s_w", 2.0 ** -(weight_bits - 2)), ("zero", 0.0), ("bits8", 8.0), ("wbits", float(weight_bits)))]
    nodes = [
        helper.make_node("Quant", ["x", "s_in", "zero", "bits8"], ["xq"], name="Quant_0",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Quant", ["w0", "s_w", "zero", "wbits"], ["Quant_1_out0"], name="Quant_1",
                         domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND"),
        helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
    ]
    graph = helper.make_graph(nodes, "bind_op",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])], inits,
                              value_info=[helper.make_tensor_value_info("xq", TensorProto.FLOAT, [1, 3, 6, 6]),
                                          helper.make_tensor_value_info("Quant_1_out0", TensorProto.FLOAT, [4, 3, 3, 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def pe_source(weight_bits):
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path, weight_bits)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        return open(os.path.join(tmp, "out", "example_output", "Cpp", "Conv_0", "pe_Conv_0.cpp")).read()


def test_narrow_weights_use_fabric():
    pragma = "BIND_OP variable=prod op=mul impl=fabric"
    assert pragma in pe_source(4)
    assert pragma not in pe_source(8)


if __name__ == "__main__":
    test_narrow_weights_use_fabric()
    print("PASS")
