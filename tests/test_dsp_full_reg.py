"""Every HLS solution of the generated TCL is synthesized with -enable_dsp_full_reg=1.

With full DSP registers each DSP uses its input, multiplier and output registers, so Vivado does not chain
DSPs through their unregistered ports. Without them a 224x224 depthwise-separable design at 5 ns had a path of
15 logic levels through the DSPs of one pe and missed timing by 0.67 ns; with them it met timing (+0.33 ns).

Model: the residual model of test_parallel_backend, today's design and a parallel design.

Run: python tests/test_dsp_full_reg.py
"""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_parallel_backend import build_residual, design


def test_every_solution_has_full_dsp_registers():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_residual(model_path)
        for tag, kw in [("today", {}), ("par", dict(parallel={"Gemm_0": (16, 3)}))]:
            tcl = open(os.path.join(design(tmp, model_path, tag, **kw), "Cpp", "TCL_file.tcl")).read()
            solutions = tcl.count("csynth_design")
            assert solutions > 5, (tag, solutions)
            assert re.findall(r"-enable_dsp_full_reg=(\d)", tcl) == ["1"] * solutions, tag


if __name__ == "__main__":
    test_every_solution_has_full_dsp_registers()
    print("PASS")
