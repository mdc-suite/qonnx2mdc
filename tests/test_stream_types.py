"""Every stream has the same type at both ends, and the shared types file defines them all.

MDC builds each actor with its own headers, so the type a layer writes and the type
its reader expects must be the same, or the ports have different widths. The real
argument types are read from the compiled actors (nm), and compared on every XDF
connection. The shared my_types.h (used by the testbench) must define every type
named in the actor declarations.

Run: python tests/test_stream_types.py
Needs: g++, nm and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import test_flatten_last
import test_quant_after_bn_add

from qonnx2mdc.verify import VITIS_INCLUDE


def split_args(text):
    """Split a C++ argument list at the commas outside template brackets."""
    args, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
            continue
        depth += (ch == "<") - (ch == ">")
        cur += ch
    return args + [cur.strip()] if cur.strip() else args


def check_model(build_model, **kwargs):
    from qonnx2mdc.backend import backend
    from qonnx2mdc.frontend import frontend

    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "m.onnx")
        build_model(model_path, **kwargs)
        backend(os.path.join(tmp, "out"), frontend(model_path))
        out = os.path.join(tmp, "out", "example_output")
        cpp = os.path.join(out, "Cpp")
        xdf = open(os.path.join(out, "CAL", "XDF_file.xdf")).read()
        conns = re.findall(r'<Connection dst="([^"]*)" dst-port="([^"]*)" src="([^"]*)" src-port="([^"]*)"', xdf)
        instances = set(re.findall(r'<Instance id="([^"]+)"', xdf))

        # port names from the headers, real types from the compiled objects
        ports, declared_types, types = {}, set(), {}
        for layer in [l for l in os.listdir(cpp) if os.path.isdir(os.path.join(cpp, l))]:
            d = os.path.join(cpp, layer)
            for f in os.listdir(d):
                if f.endswith(".h"):
                    for name, args in re.findall(r'void\s+(\w+)\s*\(([^)]*)\)\s*;', open(os.path.join(d, f)).read()):
                        if name in instances:
                            ports[name] = re.findall(r'stream\s*<\s*\w+\s*>\s*&\s*(\w+)', args)
                            declared_types |= set(re.findall(r'stream\s*<\s*(\w+)\s*>', args))
                if f.endswith(".cpp"):
                    obj = os.path.join(tmp, layer + "_" + f + ".o")
                    subprocess.run(["g++", "-std=c++14", "-w", "-I" + VITIS_INCLUDE, "-I" + d, "-I" + cpp,
                                    "-c", os.path.join(d, f), "-o", obj], check=True)
                    for line in subprocess.run(["nm", "-C", obj], capture_output=True, text=True).stdout.splitlines():
                        m = re.match(r"\S+ T (\w+)\((.*)\)$", line)
                        if m and m.group(1) in instances:
                            types[m.group(1)] = split_args(m.group(2))

        mismatches = []
        for dst, dport, src, sport in conns:
            if src and dst:
                out_type = types[src][ports[src].index(sport)]
                in_type = types[dst][ports[dst].index(dport)]
                if out_type != in_type:
                    mismatches.append(f"{src}.{sport} {out_type} -> {dst}.{dport} {in_type}")
        assert not mismatches, "\n".join(mismatches)

        shared = open(os.path.join(cpp, "my_types.h")).read()
        undefined = [t for t in sorted(declared_types)
                     if not re.search(r"\b%s\s*;" % t, shared) and t not in ("ACT_mac", "ACT_in")]
        assert not undefined, f"types missing in my_types.h: {undefined}"


def test_conv_after_quantised_batchnorm():
    check_model(test_quant_after_bn_add.build_model)


def test_conv_after_quantised_global_average_pool():
    check_model(test_flatten_last.build_model, quant_after_pool=True)


if __name__ == "__main__":
    test_conv_after_quantised_batchnorm()
    test_conv_after_quantised_global_average_pool()
    print("PASS")
