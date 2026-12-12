"""The frontend saves its cleaned model in the output folder, never next to the input.

Saving next to the input overwrote any file called new_qonnx_model.onnx in the
model folder and failed in read-only folders.

Run: python tests/test_frontend_save.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_conv_no_bias import build_model


def test_frontend_writes_only_to_the_output_folder():
    from qonnx2mdc.frontend import frontend

    with tempfile.TemporaryDirectory() as tmp:
        in_dir, out_dir = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(in_dir)
        model_path = os.path.join(in_dir, "m.onnx")
        build_model(model_path)

        frontend(model_path, out_dir)
        assert os.path.isfile(os.path.join(out_dir, "new_qonnx_model.onnx"))
        assert os.listdir(in_dir) == ["m.onnx"], os.listdir(in_dir)

        frontend(model_path)   # no output folder: nothing is written
        assert os.listdir(in_dir) == ["m.onnx"], os.listdir(in_dir)


if __name__ == "__main__":
    test_frontend_writes_only_to_the_output_folder()
    print("PASS")
