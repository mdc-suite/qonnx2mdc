"""Every layer's INPUT precision must equal the OUTPUT precision of the layer that feeds it.

The json INPUT of a layer is read by the parallel chooser (backend.py: the input bits of a word), so a wrong
INPUT can change the plan. A Relu used to record the default [32, 16] instead of the type of its producer.

Models: the synthetic residual model of test_parallel_backend (Conv_0 -> Relu_0, so the Relu input is the
exact Conv accumulator, not the default), and every model in Mnist_Training/ when that folder exists (it is
not part of the repository).

Run: python tests/test_json_sizes.py
"""
import glob
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

MODELS = os.path.join(os.path.dirname(__file__), "..", "Mnist_Training")


def build_json(model_path):
    """Run frontend + writeJson the way backend() does; return (model, json dict)."""
    import json
    from qonnx2mdc.frontend import frontend
    from qonnx2mdc.backend import writeJson
    from qonnx2mdc.writers.Initializer import Initializer

    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "m.onnx")
        shutil.copy(model_path, local)
        model = frontend(local)          # frontend saves next to the model, hence the temp copy
        init = Initializer(model)
        out = os.path.join(tmp, "json.json")
        writeJson(model, out, init)
        with open(out) as f:
            return model, json.load(f)


def mismatches(model, sizes):
    """List (layer, its INPUT, feeding layer, that layer's OUTPUT) for every disagreement."""
    bad = []
    for node in model.graph.node:
        if node.op_type in ("Quant", "BipolarQuant"):
            continue
        preds = model.find_direct_predecessors(node)
        if not preds:
            continue
        pred = preds[0]
        if pred.op_type in ("Quant", "BipolarQuant"):   # a Quant is folded into the layer before it
            qp = model.find_direct_predecessors(pred)
            if not qp:
                continue
            pred = qp[0]
        if sizes[node.name]["INPUT"] != sizes[pred.name]["OUTPUT"]:
            bad.append((node.name, sizes[node.name]["INPUT"], pred.name, sizes[pred.name]["OUTPUT"]))
    return bad


def test_relu_input_is_its_producer_output():
    from test_parallel_backend import build_residual
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.onnx")
        build_residual(path)
        model, sizes = build_json(path)
    assert sizes["Relu_0"]["INPUT"] == sizes["Conv_0"]["OUTPUT"] != [32, 16], sizes["Relu_0"]
    assert mismatches(model, sizes) == []


def test_input_precision_matches_previous_output():
    paths = sorted(glob.glob(os.path.join(MODELS, "*.onnx")))
    if not paths:
        print("SKIP: no models in", MODELS)
    for path in paths:
        model, sizes = build_json(path)
        assert mismatches(model, sizes) == [], (os.path.basename(path), mismatches(model, sizes))


if __name__ == "__main__":
    test_relu_input_is_its_producer_output()
    test_input_precision_matches_previous_output()
    print("done")
