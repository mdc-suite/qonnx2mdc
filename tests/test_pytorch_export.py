"""A raw PyTorch/Brevitas export goes through the frontend without a cleanup step first.

Such exports name nodes after the module path (/stem/stem.0/Conv), which are not C identifiers, and leave
intermediate shapes undeclared. The frontend refused the names and crashed on the missing shapes (Set4D).
It now infers the shapes and, when a name is not of the form <Op>_<number>, renames every node Conv_0,
Conv_1, ... The newer PyTorch exporter's names (node_Conv_214) are C identifiers, but not of that form.

Model: the pool model of test_parallel_backend with module-path node names and no value_info.
Check: the generated design against the QONNX executor (qonnx2mdc.verify), and the node names after the frontend.

Run: python tests/test_pytorch_export.py
Needs: make, g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import sys
import tempfile

import numpy as np
import onnx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_parallel_backend import build_pool
from qonnx2mdc.verify import VITIS_INCLUDE, load_model, verify


def module_path_name(i, node):
    return f"/block/{node.name.lower()}.0/{node.op_type}"


def new_exporter_name(i, node):
    """As torch.onnx names them since PyTorch moved to torch.export: a C identifier, but not <Op>_<number>."""
    return f"node_{node.op_type}_{200 + i}"


def build_export_like(path, rename=module_path_name):
    build_pool(path)
    m = onnx.load(path)
    for i, n in enumerate(m.graph.node):
        n.name = rename(i, n)
    del m.graph.value_info[:]
    onnx.save(m, path)


def test_new_exporter_names():
    """Needs no Vitis HLS headers: the frontend renames, and the backend writes the design."""
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build_export_like(model, new_exporter_name)
        out = os.path.join(tmp, "out")
        generated = frontend(model, out)
        names = [n.name for n in generated.graph.node]
        assert all(re.fullmatch(r"[A-Za-z]+_\d+", n) for n in names), names
        backend(out, generated)


def test_verify_puts_the_onnx_opset_first():
    """The reference model of the check must run when a custom domain is listed before the ONNX opset."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.onnx")
        build_pool(path)
        m = onnx.load(path)
        onnx_version = next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        del m.opset_import[:]
        m.opset_import.add(domain="qonnx.custom_op.general", version=2)
        m.opset_import.add(domain="", version=onnx_version)
        onnx.save(m, path)
        first = load_model(path).model.opset_import[0]
        assert (first.domain, first.version) == ("", onnx_version), first


def test_module_path_names_and_missing_shapes():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build_export_like(model)
        out = os.path.join(tmp, "out")
        generated = frontend(model, out)
        names = [n.name for n in generated.graph.node]
        assert all(re.fullmatch(r"[A-Za-z]+_\d+", n) for n in names), names
        backend(out, generated)
        x = np.random.default_rng(0).uniform(0, 1, (2, 2, 8, 8)).astype(np.float32)
        hw, ref, left = verify(model, out, x)
        assert left == 0 and np.abs(hw - ref).max() <= 0.05, (left, np.abs(hw - ref).max())


if __name__ == "__main__":
    test_new_exporter_names()
    test_verify_puts_the_onnx_opset_first()
    test_module_path_names_and_missing_shapes()
    print("done")
