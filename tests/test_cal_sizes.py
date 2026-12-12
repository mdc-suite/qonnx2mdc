"""Every CAL port has the bit width of the HLS stream on the same port.

MDC builds the FIFOs and the wiring from the CAL sizes, the HLS actors use the C++ types: if
they differ, the hardware connects a 17-bit port to a 32-bit FIFO. A quantised Conv writes its
exact accumulator (here 17-20 bits), so its CAL output, and the CAL input of the BatchNorm or
Relu that reads it, must not be the default 32 bits.

Model: x -> Quant_0 -> Conv_0 (8-bit weights) -> BatchNormalization_0 -> Relu_0 -> Quant_1
          -> Conv_1 (8-bit weights) -> Relu_1 -> Quant_2 -> GlobalAveragePool_0

Run: python tests/test_cal_sizes.py
"""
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
             (("w0", rng.uniform(-1, 1, (4, 3, 3, 3))), ("b0", np.zeros(4)),
              ("w1", rng.uniform(-1, 1, (4, 4, 3, 3))), ("b1", np.zeros(4)),
              ("gamma", rng.uniform(0.5, 1.5, 4)), ("beta", rng.standard_normal(4)),
              ("mean", rng.standard_normal(4)), ("var", rng.uniform(0.5, 1.5, 4)),
              ("s_a", 2.0 ** -4), ("s_w", 2.0 ** -6), ("zero", 0.0), ("bits8", 8.0))]

    def quant(inp, out, scale, name):
        return helper.make_node("Quant", [inp, scale, "zero", "bits8"], [out], name=name,
                                domain="qonnx.custom_op.general", signed=1, narrow=0, rounding_mode="ROUND")

    nodes = [
        quant("x", "xq", "s_a", "Quant_0"),
        quant("w0", "Quant_3_out0", "s_w", "Quant_3"),
        helper.make_node("Conv", ["xq", "Quant_3_out0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_0"),
        helper.make_node("BatchNormalization", ["c0", "gamma", "beta", "mean", "var"], ["bn"],
                         name="BatchNormalization_0"),
        helper.make_node("Relu", ["bn"], ["r0"], name="Relu_0"),
        quant("r0", "q1", "s_a", "Quant_1"),
        quant("w1", "Quant_4_out0", "s_w", "Quant_4"),
        helper.make_node("Conv", ["q1", "Quant_4_out0", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1, dilations=[1, 1], name="Conv_1"),
        helper.make_node("Relu", ["c1"], ["r1"], name="Relu_1"),
        quant("r1", "q2", "s_a", "Quant_2"),
        helper.make_node("GlobalAveragePool", ["q2"], ["o"], name="GlobalAveragePool_0"),
    ]
    shape = [1, 4, 6, 6]
    graph = helper.make_graph(nodes, "cal_sizes",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 1, 1])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, shape)
                                          for t in ("c0", "bn", "r0", "q1", "c1", "r1", "q2")]
                              + [helper.make_tensor_value_info("xq", TensorProto.FLOAT, [1, 3, 6, 6]),
                                 helper.make_tensor_value_info("Quant_3_out0", TensorProto.FLOAT, [4, 3, 3, 3]),
                                 helper.make_tensor_value_info("Quant_4_out0", TensorProto.FLOAT, [4, 4, 3, 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                    helper.make_opsetid("qonnx.custom_op.general", 1)])
    onnx.save(model, path)


def port_mismatches(example_output):
    """(actor, port, CAL size, HLS width) for every port whose two sizes differ."""
    cal, cpp = os.path.join(example_output, "CAL"), os.path.join(example_output, "Cpp")
    bad = []
    for layer in os.listdir(cpp):
        d = os.path.join(cpp, layer)
        if not os.path.isdir(d):
            continue
        text = "".join(open(os.path.join(d, f)).read() for f in os.listdir(d) if f.endswith(".h"))
        widths = {n: int(w) for w, n in re.findall(r"typedef\s+ap_u?fixed<\s*(\d+)[^>]*>\s*(\w+)\s*;", text)}
        sizes = {k: int(v) for k, v in re.findall(r"#define\s+(\w+)\s+(\d+)", text)}
        for elem, count, n in re.findall(r"typedef\s+struct\s+\w+\s*\{\s*(\w+)\s+\w+\[(\w+)\];\s*\}\s*(\w+)\s*;", text):
            widths[n] = widths[elem] * sizes[count]
        # parallel design words: ap_uint<N * T::width> (N values of T) and ap_uint<N>
        for count, elem, n in re.findall(r"typedef\s+ap_uint<\s*(\d+)\s*\*\s*(\w+)::width\s*>\s*(\w+)\s*;", text):
            widths[n] = int(count) * widths[elem]
        widths.update({n: int(w) for w, n in re.findall(r"typedef\s+ap_uint<\s*(\d+)\s*>\s*(\w+)\s*;", text)})
        for name, args in re.findall(r"void\s+(\w+)\s*\(([^)]*)\)\s*;", text):
            cal_file = os.path.join(cal, name + ".cal")
            if not os.path.isfile(cal_file):
                continue
            cal_sizes = {p: int(s) for s, p in re.findall(r"int\(size=(\d+)\)\s*(\w+)", open(cal_file).read())}
            for t, p in re.findall(r"stream\s*<\s*(\w+)\s*>\s*&\s*(\w+)", args):
                if cal_sizes.get(p) != widths.get(t):
                    bad.append((name, p, cal_sizes.get(p), widths.get(t)))
    return bad


def test_cal_port_sizes_match_hls_types():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        bad = port_mismatches(os.path.join(tmp, "out", "example_output"))
        for b in bad:
            print("%-28s %-12s CAL %s  HLS %s" % b)
        assert not bad


def test_cal_port_sizes_parallel_design():
    """The same on the parallel design: S-wide words (ap_uint<N * T::width>), converters (ap_uint<N>)."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path), parallel=True, target_fps=1e7)
        out = os.path.join(tmp, "out", "example_output")
        assert "convert_" in open(os.path.join(out, "CAL", "XDF_file.xdf")).read()
        bad = port_mismatches(out)
        for b in bad:
            print("%-28s %-12s CAL %s  HLS %s" % b)
        assert not bad


if __name__ == "__main__":
    test_cal_port_sizes_match_hls_types()
    test_cal_port_sizes_parallel_design()
    print("PASS")
