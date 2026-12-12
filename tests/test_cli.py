"""The command line: qonnx2mdc MODEL OUTPUT_FOLDER (python -m qonnx2mdc).

It read sys.argv[1] and sys.argv[2] before argparse, so "--help" alone crashed with an
IndexError instead of printing the usage.

The frontend and backend imported TensorFlow only to clear a Keras session and print its version;
that took about a second per run and made TensorFlow a dependency. They now import without it.

Run: python tests/test_cli.py
"""
import os
import subprocess
import sys

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
# the subprocesses import the package from src/, as the tests do (an installed copy would also do)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
CLI = [sys.executable, "-m", "qonnx2mdc"]


def test_help():
    r = subprocess.run(CLI + ["--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "usage:" in r.stdout, r.stderr[-500:]
    assert "--target-fps" in r.stdout and "--clock-mhz" in r.stdout and "--parallel" in r.stdout
    assert "--part" in r.stdout


def test_parallel_flag():
    """--parallel writes the parallel design: the (S, P) of every layer in the json."""
    import json
    import tempfile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_backend import build_pool
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build_pool(model)
        r = subprocess.run(CLI + [model, os.path.join(tmp, "out"), "--parallel", "--target-fps", "1e6"],
                           capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), "..", "src"))
        assert r.returncode == 0, r.stderr[-1000:]
        sizes = json.load(open(os.path.join(tmp, "out", "example_output", "json.json")))
        assert sizes["Conv_1"]["PARALLEL"][1] > 1, sizes["Conv_1"]
        assert "pe_Conv_1" in open(os.path.join(tmp, "out", "example_output", "perf_report.txt")).read()


def test_part_flag():
    """--part sets the part of every HLS synthesis script; without it the default part stays."""
    import tempfile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_backend import build_pool
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.join(tmp, "m.onnx")
        build_pool(model)
        for args, part in [(["--part", "xczu9eg-ffvb1156-2-e"], "xczu9eg-ffvb1156-2-e"), ([], "xck26-sfvc784-2LV-c")]:
            out = os.path.join(tmp, "out" + str(len(args)))
            r = subprocess.run(CLI + [model, out] + args, capture_output=True, text=True,
                               cwd=os.path.join(os.path.dirname(__file__), "..", "src"))
            assert r.returncode == 0, r.stderr[-1000:]
            tcl = open(os.path.join(out, "example_output", "Cpp", "TCL_file.tcl")).read()
            assert tcl.count("set_part {" + part + "}") == tcl.count("set_part") > 0, part



def test_relative_output_folder():
    """An output folder given relative to the working folder, as in the README. The writers used to join
    it onto their actor folder (out/example_output/Cpp/Conv_0/out/...) and the run failed."""
    import tempfile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_backend import build_pool
    with tempfile.TemporaryDirectory() as tmp:
        build_pool(os.path.join(tmp, "m.onnx"))
        r = subprocess.run(CLI + ["m.onnx", "out"], capture_output=True, text=True, cwd=tmp)
        assert r.returncode == 0, r.stderr[-1000:]
        assert os.path.isfile(os.path.join(tmp, "out", "example_output", "Cpp", "my_sizes.h"))
        assert not os.path.exists(os.path.join(tmp, "out", "example_output", "Cpp", "Conv_1", "out"))


def test_no_tensorflow_needed():
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    code = "import sys; sys.modules['tensorflow'] = None; import qonnx2mdc.frontend, qonnx2mdc.backend"
    r = subprocess.run([sys.executable, "-c", code], cwd=src, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]


if __name__ == "__main__":
    test_help()
    test_relative_output_folder()
    test_parallel_flag()
    test_part_flag()
    test_no_tensorflow_needed()
    print("PASS")
