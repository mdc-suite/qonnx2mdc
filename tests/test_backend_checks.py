"""Backend input checks: models the backend cannot turn into hardware are refused with a clear error.

An op with no writer used to be skipped with a printed message, so the generated network
silently missed a layer. Now the backend stops before writing anything.
The same holds for Conv attributes the line buffer cannot follow: asymmetric pads and
dilations used to be ignored, so the output was computed with the wrong window.

Run: python tests/test_backend_checks.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def save_conv_then(path, op_type, kernel=3, pads=(1, 1, 1, 1), dilations=(1, 1)):
    """Conv_0 -> <op_type>_0 -> MaxPool_0, float weights on the 2^-6 grid.
    The Conv attributes must keep the 6x6 size."""
    w = np.round(np.random.default_rng(0).uniform(-1, 1, (4, 3, kernel, kernel)) * 64) / 64
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[kernel, kernel], pads=list(pads),
                              strides=[1, 1], group=1, dilations=list(dilations), name="Conv_0"),
             helper.make_node(op_type, ["y"], ["r"], name=op_type + "_0"),
             helper.make_node("MaxPool", ["r"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])],
                              [numpy_helper.from_array(w.astype(np.float32), "w"),
                               numpy_helper.from_array(np.zeros(4, np.float32), "b")],
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y", "r")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)


def test_unsupported_op_is_refused():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_then(model_path, "Tanh")
        try:
            backend(os.path.join(tmp, "out"), frontend(model_path))
        except NotImplementedError as e:
            assert "Tanh_0 (Tanh)" in str(e), e
        else:
            raise AssertionError("a network with a Tanh was generated without it")


def test_conv_window_attributes_are_checked():
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        for attrs, message in (({"kernel": 2, "pads": (1, 1, 0, 0)}, "asymmetric pads"),
                               ({"pads": (2, 2, 2, 2), "dilations": (2, 2)}, "dilations")):
            save_conv_then(model_path, "Relu", **attrs)
            try:
                backend(os.path.join(tmp, "out_" + message.split()[0]), frontend(model_path))
            except NotImplementedError as e:
                assert message in str(e), e
            else:
                raise AssertionError(f"Conv with {attrs} was generated")


def test_relu_as_last_node():
    """Conv_0 -> Relu_0 as the network output: writeJson read the node after the Relu and crashed."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    w = np.round(np.random.default_rng(0).uniform(-1, 1, (4, 3, 3, 3)) * 64) / 64
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Relu", ["y"], ["o"], name="Relu_0")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 6, 6])],
                              [numpy_helper.from_array(w.astype(np.float32), "w"),
                               numpy_helper.from_array(np.zeros(4, np.float32), "b")],
                              value_info=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), model_path)
        model = frontend(model_path)
        from qonnx2mdc.backend import writeJson
        from qonnx2mdc.writers.Initializer import Initializer
        writeJson(model, os.path.join(tmp, "json.json"), Initializer(model))
        sizes = json.load(open(os.path.join(tmp, "json.json")))
        assert sizes["Relu_0"]["OUTPUT"] == [32, 16], sizes["Relu_0"]     # no Quant after it: the default

        # the XDF writer also looked for the node after the Relu
        backend(os.path.join(tmp, "out"), model)
        xdf = open(os.path.join(tmp, "out", "example_output", "CAL", "XDF_file.xdf")).read()
        assert 'dst="" dst-port="' in xdf and 'src="Relu_0" src-port="output_0"' in xdf


def test_quant_right_after_conv_is_refused():
    """Conv_0 -> Quant_0 -> Relu_0: the pe would write its accumulator type and the Quant rounding
    would be lost (before: a TypeError in the XDF writer). Now refused with the Conv name."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    from test_quant_nodes import build_act_quant_model

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_act_quant_model(model_path)
        try:
            backend(os.path.join(tmp, "out"), frontend(model_path))
        except NotImplementedError as e:
            assert "Conv_0" in str(e), e
        else:
            raise AssertionError("Conv -> Quant was generated")


def save_conv_relu_pool(path, **pool_attrs):
    """Conv_0 -> Relu_0 -> MaxPool_0 (kernel 2, other attributes given), 6x6 input."""
    w = np.round(np.random.default_rng(0).uniform(-1, 1, (4, 3, 3, 3)) * 64) / 64
    out = 6 + sum(pool_attrs.get("pads", [0, 0, 0, 0])[::2]) - 2
    out = out // pool_attrs.get("strides", [1, 1])[0] + 1
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Relu", ["y"], ["r"], name="Relu_0"),
             helper.make_node("MaxPool", ["r"], ["o"], kernel_shape=[2, 2], name="MaxPool_0", **pool_attrs)]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, out, out])],
                              [numpy_helper.from_array(w.astype(np.float32), "w"),
                               numpy_helper.from_array(np.zeros(4, np.float32), "b")],
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y", "r")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)


def test_maxpool_attributes():
    """No strides attribute means stride 1 (ONNX default); the writer used stride 0, which never
    moves the window. Pads are refused: the window loop does not pad."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_relu_pool(model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        sizes = open(os.path.join(tmp, "out", "example_output", "Cpp", "MaxPool_0", "layer_sizes_MaxPool_0.h")).read()
        assert "#define stride_h_m0 1" in sizes and "#define stride_w_m0 1" in sizes, sizes

        save_conv_relu_pool(model_path, strides=[2, 2], pads=[1, 1, 1, 1])
        try:
            backend(os.path.join(tmp, "out2"), frontend(model_path))
        except NotImplementedError as e:
            assert "MaxPool_0" in str(e), e
        else:
            raise AssertionError("MaxPool with pads was generated")


def test_quant_found_by_op_type():
    """Conv_0 -> Relu_0 -> activation Quant named "Act_0" -> Conv_1. The previous layer of Conv_1
    is Relu_0; the Quant used to be recognised only when "Quant" was in its name."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    rng = np.random.default_rng(0)
    w = {n: np.round(rng.uniform(-1, 1, (4, c, 3, 3)) * 64) / 64 for n, c in (("w0", 3), ("w1", 4))}
    nodes = [helper.make_node("Conv", ["x", "w0", "b"], ["y0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Relu", ["y0"], ["r"], name="Relu_0"),
             helper.make_node("Quant", ["r", "s", "zero", "bits"], ["rq"], name="Act_0", domain="qonnx.custom_op.general",
                              signed=0, narrow=0, rounding_mode="ROUND"),
             helper.make_node("Conv", ["rq", "w1", "b"], ["y1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_1"),
             helper.make_node("MaxPool", ["y1"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    inits = [numpy_helper.from_array(v.astype(np.float32), n) for n, v in w.items()] + \
            [numpy_helper.from_array(np.asarray(v, np.float32), n) for n, v in
             (("b", np.zeros(4)), ("s", 2.0 ** -4), ("zero", 0.0), ("bits", 8.0))]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])], inits,
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("y0", "r", "rq", "y1")])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13),
                                                          helper.make_opsetid("qonnx.custom_op.general", 1)]), model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        header = open(os.path.join(tmp, "out", "example_output", "Cpp", "Conv_1", "line_buffer_Conv_1.h")).read()
        assert "ACT_r0" in header and "ACT_a0" not in header, header


def test_chw_of_shapes():
    """Writers read (channels, height, width) from a 4D or 2D shape. The 2D branch of four writers
    read shape[2], an IndexError for an [N, 1] shape, and unpacked two values into three otherwise."""
    from qonnx2mdc.writers.HLSWriter import HLSWriter

    assert HLSWriter.chw([1, 8, 5, 5]) == (8, 5, 5)
    assert HLSWriter.chw([1, 10]) == (1, 1, 10)
    assert HLSWriter.chw([-1, 10]) == (1, 1, 10)
    assert HLSWriter.chw([10, 1]) == (1, 1, 10)
    try:
        HLSWriter.chw([3, 10])
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a batch of 3 was accepted")


def test_node_name_is_checked():
    """A node name is used as a folder name and as a C++ function name; "../x" used to create a
    folder outside the output folder."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_then(model_path, "Relu")
        model = frontend(model_path)
        model.graph.node[0].name = "../escaped_0"
        try:
            backend(os.path.join(tmp, "a", "out"), model)
        except ValueError as e:
            assert "../escaped_0" in str(e), e
        else:
            raise AssertionError("a node name with a path was accepted")
        assert not os.path.exists(os.path.join(tmp, "a", "out", "escaped_0"))


def test_xdf_source_by_exact_tensor_name():
    """Conv_0 writes tensor "a_long", Relu_0 writes "a", MaxPool_0 reads "a". The XDF writer found the
    source of a tensor with a substring test, so "_a" matched Conv_0's "_a_long" first."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    w = np.round(np.random.default_rng(0).uniform(-1, 1, (4, 3, 3, 3)) * 64) / 64
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["a_long"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Relu", ["a_long"], ["a"], name="Relu_0"),
             helper.make_node("MaxPool", ["a"], ["o"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 4, 3, 3])],
                              [numpy_helper.from_array(w.astype(np.float32), "w"),
                               numpy_helper.from_array(np.zeros(4, np.float32), "b")],
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6])
                                          for t in ("a_long", "a")])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        xdf = open(os.path.join(tmp, "out", "example_output", "CAL", "XDF_file.xdf")).read()
        import re
        sources = re.findall(r'<Connection dst="([^"]*)" dst-port="[^"]*" src="([^"]*)"', xdf)
        into_pool = [src for dst, src in sources if "mp_0" in dst or dst == "MaxPool_0"]
        assert "Relu_0" in into_pool and "pe_Conv_0" not in into_pool, sources


def test_type_tag():
    """One rule for the type suffix of every layer (it was copied in 35 places)."""
    from qonnx2mdc.writers.HLSWriter import type_tag

    assert [type_tag(n) for n in ("Conv_3", "Concat_1", "GlobalAveragePool_0", "Relu_12")] == \
        ["c3", "cat1", "gap0", "r12"]
    try:
        type_tag("conv1")
    except ValueError as e:
        assert "conv1" in str(e)
    else:
        raise AssertionError("a name without _<number> was accepted")


def test_tcl_writer_cleans_hls_folder_with_subfolders():
    """The TCL writer empties HLS/ except fifo_gen.v; a folder in it (an old Vitis project)
    made os.remove fail with IsADirectoryError."""
    from qonnx2mdc.writers.TCLWriter import TCLWriter

    with tempfile.TemporaryDirectory() as tmp:
        hls = os.path.join(tmp, "HLS")
        os.makedirs(os.path.join(hls, "old_project", "solution"))
        for name in ("fifo_gen.v", "stale.tcl"):
            open(os.path.join(hls, name), "w").close()
        TCLWriter([], tmp)
        assert os.listdir(hls) == ["fifo_gen.v"], os.listdir(hls)


def test_backend_keeps_the_model():
    """The backend put every node in the qonnx custom domain, so after it a Conv was no longer a
    standard ONNX op and the model could not be run or saved as valid ONNX."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_then(model_path, "Relu")
        model = frontend(model_path)
        backend(os.path.join(tmp, "out"), model)
        assert [n.domain for n in model.graph.node if n.op_type != "Quant"] == ["", "", ""], \
            [(n.name, n.domain) for n in model.graph.node]


def test_tensor_names_with_slashes_and_dots():
    """PyTorch exports name tensors like "/conv1/Conv_output_0" and "input.1". The Initializer
    rewrote node inputs (not outputs) to "_conv1_Conv_output_0", so layers lost their links."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    w = np.round(np.random.default_rng(0).uniform(-1, 1, (4, 3, 3, 3)) * 64) / 64
    y, r = "/conv1/Conv_output_0", "/relu/Relu_output_0"
    nodes = [helper.make_node("Conv", ["input.1", "conv1.weight", "conv1.bias"], [y], kernel_shape=[3, 3],
                              pads=[1, 1, 1, 1], name="Conv_0"),
             helper.make_node("Relu", [y], [r], name="Relu_0"),
             helper.make_node("MaxPool", [r], ["output"], kernel_shape=[2, 2], strides=[2, 2], name="MaxPool_0")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("input.1", TensorProto.FLOAT, [1, 3, 6, 6])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 3, 3])],
                              [numpy_helper.from_array(w.astype(np.float32), "conv1.weight"),
                               numpy_helper.from_array(np.zeros(4, np.float32), "conv1.bias")],
                              value_info=[helper.make_tensor_value_info(t, TensorProto.FLOAT, [1, 4, 6, 6]) for t in (y, r)])
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), model_path)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        from test_cal_sizes import port_mismatches
        assert not port_mismatches(os.path.join(tmp, "out", "example_output"))
        xdf = open(os.path.join(tmp, "out", "example_output", "CAL", "XDF_file.xdf")).read()
        assert 'src="pe_Conv_0"' in xdf and 'src="Relu_0"' in xdf, xdf


if __name__ == "__main__":
    test_tensor_names_with_slashes_and_dots()
    test_backend_keeps_the_model()
    test_tcl_writer_cleans_hls_folder_with_subfolders()
    test_type_tag()
    test_xdf_source_by_exact_tensor_name()
    test_node_name_is_checked()
    test_chw_of_shapes()
    test_quant_found_by_op_type()
    test_maxpool_attributes()
    test_quant_right_after_conv_is_refused()
    test_relu_as_last_node()
    test_unsupported_op_is_refused()
    test_conv_window_attributes_are_checked()
    print("PASS")
