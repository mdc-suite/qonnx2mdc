"""A raw PyTorch/Brevitas export goes through the frontend without a cleanup step first.

Such exports name nodes after the module path (/stem/stem.0/Conv), which are not C identifiers, and leave
intermediate shapes undeclared. The frontend refused the names and crashed on the missing shapes (Set4D).
It now infers the shapes and, when a name is not a C identifier, renames every node Conv_0, Conv_1, ...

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
from qonnx2mdc.verify import VITIS_INCLUDE, verify


def build_export_like(path):
    build_pool(path)
    m = onnx.load(path)
    for n in m.graph.node:
        n.name = f"/block/{n.name.lower()}.0/{n.op_type}"
    del m.graph.value_info[:]
    onnx.save(m, path)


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
    test_module_path_names_and_missing_shapes()
    print("done")
