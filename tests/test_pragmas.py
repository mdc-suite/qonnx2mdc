"""Generated HLS pragmas must be ones Vitis HLS 2022.2 accepts.

DATA_PACK was removed in Vitis HLS: csynth prints "the pragma is not supported and will be
ignored" for it. The struct streams (weight and bias items) now use aggregate, which packs the
struct into one word like DATA_PACK did (csynth of a small Conv: same 128-bit weight port, same
resources, and no warning).

Run: python tests/test_pragmas.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_no_data_pack():
    from backend import backend
    from frontend import frontend
    from test_backend_checks import save_conv_then

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        save_conv_then(model_path, "Relu")
        backend(os.path.join(tmp, "out"), frontend(model_path))
        conv = os.path.join(tmp, "out", "example_output", "Cpp", "Conv_0")
        code = "".join(open(os.path.join(conv, f)).read() for f in os.listdir(conv) if f.endswith(".cpp"))
        assert "DATA_PACK" not in code
        assert code.count("#pragma HLS aggregate variable=") == 4, code.count("#pragma HLS aggregate variable=")


if __name__ == "__main__":
    test_no_data_pack()
    print("PASS")
