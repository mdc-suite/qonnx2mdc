"""Cycle model of the generated actors (src/perf_model.py).

Counts on a small Conv -> Relu -> MaxPool model, checked by hand from the loop trip counts,
with the pe fully unrolled and folded; and every actor of the generated XDF has a row.
The model was checked against the csynth reports of a MobileNetV2 (81 actors, max error 3.9 %).

Run: python tests/test_perf_model.py
"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def generate(tmp):
    from backend import backend
    from frontend import frontend
    from test_backend_checks import save_conv_then

    model_path = os.path.join(tmp, "m.onnx")
    save_conv_then(model_path, "Relu")       # Conv_0 3->4, 3x3 pad 1 on 6x6; Relu_0; MaxPool_0 2x2 stride 2
    model = frontend(model_path, os.path.join(tmp, "out"))
    backend(os.path.join(tmp, "out"), model)
    return model


def test_counts_and_folding():
    from perf_model import actor_cycles

    with tempfile.TemporaryDirectory() as tmp:
        model = generate(tmp)
        cycles = {r["actor"]: r["cycles"] for r in actor_cycles(model)}
        window = 3 * 3 * 3                                       # K*K*Ci values per output pixel
        assert cycles == {"line_buffer_Conv_0": 8 * 8 * 3 + 36 * window,   # padded input, then windows
                          "weight_Conv_0": 36 * window,
                          "bias_Conv_0": 36,
                          "pe_Conv_0": 36 * window,             # 27 reads + 4 writes <= 64: they overlap
                          "Relu_0": 4 * 6 * 6,
                          "line_buffer_mp_0": 6 * 6 * 4 + 9 * 16,
                          "MaxPool_0": 9 * 16}, cycles

        folded = {r["actor"]: r for r in actor_cycles(model, lanes={"Conv_0": 1})}
        assert folded["pe_Conv_0"]["lanes"] == 1
        assert folded["weight_Conv_0"]["cycles"] == 36 * window * 4    # each window value replayed for 4 outputs
        assert folded["pe_Conv_0"]["cycles"] == 36 * (window * 4 + 4 + 5)   # 112 > 64: reads, writes, overhead

        try:
            actor_cycles(model, lanes={"Conv_0": 3})
        except AssertionError as e:
            assert "do not divide" in str(e), e
        else:
            raise AssertionError("3 lanes accepted for 4 output channels")


def test_every_xdf_actor_has_a_row():
    from perf_model import actor_cycles

    with tempfile.TemporaryDirectory() as tmp:
        model = generate(tmp)
        xdf = open(os.path.join(tmp, "out", "example_output", "CAL", "XDF_file.xdf")).read()
        instances = set(re.findall(r'<Instance id="([^"]+)"', xdf))
        assert instances == {r["actor"] for r in actor_cycles(model)}, instances


if __name__ == "__main__":
    test_counts_and_folding()
    test_every_xdf_actor_has_a_row()
    print("PASS")
