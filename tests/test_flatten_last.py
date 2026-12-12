"""A classifier ending with GlobalAveragePool -> 1x1 Conv -> Flatten must generate.

Classifier heads often end with a Flatten. RemoveFlatten deletes it and gives its
output name to the Conv, which must keep the 4D shape [1, C, 1, 1]: the Conv writer
reads (channels, height, width) from it. Brevitas also puts a Quant after the
average pool: it sets the pool output precision, and the Conv must be connected to
the pool. The network output comes from the pe actor of the last Conv.

Run: python tests/test_flatten_last.py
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


def build_model(path, quant_after_pool=False):
    """GlobalAveragePool_0 [-> Quant_0 (8 bit, scale 2^-4)] -> Conv_0 (1x1, 4 -> 10) -> Flatten."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(rng.standard_normal((10, 4, 1, 1)).astype(np.float32), "w"),
             numpy_helper.from_array(rng.standard_normal(10).astype(np.float32), "b")]
    nodes = [helper.make_node("GlobalAveragePool", ["x"], ["g"], name="GlobalAveragePool_0")]
    conv_in = "g"
    if quant_after_pool:
        inits += [numpy_helper.from_array(np.asarray(v, dtype=np.float32), n)
                  for n, v in (("scale", 2.0 ** -4), ("zero", 0.0), ("bits8", 8.0))]
        nodes.append(helper.make_node("Quant", ["g", "scale", "zero", "bits8"], ["q"], name="Quant_0",
                                      domain="qonnx.custom_op.general", signed=1, narrow=0,
                                      rounding_mode="ROUND"))
        conv_in = "q"
    nodes += [
        helper.make_node("Conv", [conv_in, "w", "b"], ["y"], kernel_shape=[1, 1], pads=[0, 0, 0, 0],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("Flatten", ["y"], ["o"], axis=1, name="Flatten_0"),
    ]
    graph = helper.make_graph(nodes, "flatten_last",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 10])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 1, 1])
                                          for t in ("g", "q") if quant_after_pool or t == "g"])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(onnx.shape_inference.infer_shapes(model), path)


def xdf_sources(out):
    """{(dst, dst port): src} of every connection in the generated XDF."""
    cal = os.path.join(out, "CAL")
    xdf = open(os.path.join(cal, [f for f in os.listdir(cal) if f.endswith(".xdf")][0])).read()
    return {(d, p): s for d, p, s in re.findall(r'<Connection dst="([^"]*)" dst-port="([^"]*)" src="([^"]*)"', xdf)}


def test_flatten_as_last_node_keeps_4d_conv_output():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        model = frontend(model_path)
        conv = [n for n in model.graph.node if n.op_type == "Conv"][0]
        assert model.get_tensor_shape(conv.output[0]) == [1, 10, 1, 1], model.get_tensor_shape(conv.output[0])

        backend(os.path.join(tmp, "out"), model)
        out = os.path.join(tmp, "out", "example_output")
        assert os.path.isfile(os.path.join(out, "Cpp", "Conv_0", "layer_sizes_Conv_0.h"))
        # the last Conv drives the network output through its pe actor
        assert [s for (d, _), s in xdf_sources(out).items() if d == ""] == ["pe_Conv_0"], xdf_sources(out)


def test_quant_after_global_average_pool():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path, quant_after_pool=True)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        out = os.path.join(tmp, "out", "example_output")

        with open(os.path.join(out, "json.json")) as f:
            assert json.load(f)["GlobalAveragePool_0"]["OUTPUT"] == [8, 4]
        sources = xdf_sources(out)
        assert sources[("line_buffer_Conv_0", "input_0")] == "GlobalAveragePool_0", sources
        assert [s for (d, _), s in sources.items() if d == ""] == ["pe_Conv_0"], sources


if __name__ == "__main__":
    test_flatten_as_last_node_keeps_4d_conv_output()
    test_quant_after_global_average_pool()
    print("PASS")
