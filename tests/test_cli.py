"""The command line: python src/qonnx2mdc.py MODEL OUTPUT_FOLDER.

It read sys.argv[1] and sys.argv[2] before argparse, so "--help" alone crashed with an
IndexError instead of printing the usage.

Run: python tests/test_cli.py
"""
import os
import subprocess
import sys

CLI = os.path.join(os.path.dirname(__file__), "..", "src", "qonnx2mdc.py")


def test_help():
    r = subprocess.run([sys.executable, CLI, "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "usage:" in r.stdout, r.stderr[-500:]


if __name__ == "__main__":
    test_help()
    print("PASS")
