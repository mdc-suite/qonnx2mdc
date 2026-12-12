"""Every XDF connection carries its FIFO depth (bufferSize): the skip input of a residual Add keeps the depth of
perf_model.skip_fifo_depths, every other connection gets XDFWriter.FIFO_DEPTH (32) instead of MDC's default of 64.

MDC builds every FIFO as distributed RAM: a 64-deep FIFO costs twice the LUTs of a 32-deep one, and on the
224x224 depthwise-separable design the FIFOs took 116 k LUT. The network output has no FIFO and no bufferSize.

Model: the residual model of test_parallel_backend (Conv, Relu, depthwise Conv, 1x1 Conv, Add, Concat,
GlobalAveragePool, Gemm), today's design and a parallel design with width converters.

Run: python tests/test_fifo_depth.py
"""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_parallel_backend import build_residual, design
from qonnx2mdc.writers.XDFWriter import FIFO_DEPTH


def depths(example_output):
    """{(dst, dst-port): bufferSize or None} of every connection of the XDF."""
    root = ET.parse(os.path.join(example_output, "CAL", "XDF_file.xdf")).getroot()
    out = {}
    for c in root.iter("Connection"):
        v = [e.get("value") for a in c.iter("Attribute") if a.get("name") == "bufferSize" for e in a.iter("Expr")]
        out[(c.get("dst"), c.get("dst-port"))] = int(v[0]) if v else None
    return out


def test_every_fifo_has_a_depth():
    assert FIFO_DEPTH == 32
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_residual(model_path)
        for tag, kw in [("today", {}), ("par", dict(parallel={"Gemm_0": (16, 3)}))]:
            d = depths(design(tmp, model_path, tag, **kw))
            skip = {k: v for k, v in d.items() if k[0] == "Add_0" and v != FIFO_DEPTH}
            assert len(skip) == 1 and list(skip.values())[0] >= 64, (tag, skip)
            assert all(v is None for (dst, _), v in d.items() if not dst), (tag, d)       # network output
            rest = [v for k, v in d.items() if k[0] and k not in skip]
            assert len(rest) > 10 and set(rest) == {FIFO_DEPTH}, (tag, d)


if __name__ == "__main__":
    test_every_fifo_has_a_depth()
    print("PASS")
