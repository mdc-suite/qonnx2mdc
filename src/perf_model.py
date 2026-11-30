# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)

"""Cycle model of the generated dataflow: cycles per image of every actor, and the slowest one.

Every actor is a stage of a streaming pipeline, so the network runs at one image every
`period` cycles, where `period` is the cycles of the slowest actor. The counts below are the
trip counts of the loops in each writer's template (one stream access per cycle):

  Conv line buffer  reads every (padded) input value, then writes a K*K*Ci window per output pixel
  Conv weight       one weight item per input value of the window, per output pixel
  Conv bias         one bias item per output pixel
  Conv pe           per output pixel: K*K*Ci reads, each feeding Co/group MACs, then Co writes
                    (both overlap when they total at most HLS_PIPELINE_LOOPS: HLS pipelines the pixel loop)
  Gemm              Ci reads (Co MACs each), Co bias loads and Co writes; weights are in the actor
  MaxPool           line buffer as for a Conv; the pe reads K*K values per output
  GAP               reads H*W*C, writes C
  Relu, BN, Sigmoid, Add   one cycle per output value; Concat one per input value

`lanes` is the number of MACs a pe runs in parallel; today it is Co/group (fully unrolled).
With folding (P lanes, P divides Co/group) each window value is replayed ceil(Co/group / P)
times, and the pe and weight cycles grow by that factor.

Checked on the csynth reports of a MobileNetV2 (MNIST): the pe takes about PE_PIXEL_OVERHEAD more
cycles per output pixel; the other actors are within a few cycles. The line buffers were checked
with Verilog cosim: 8 to 11 % above the count.
"""
import math

from onnx import helper

PE_PIXEL_OVERHEAD = 5     # cycles per output pixel of a Conv pe on top of its reads and writes (csynth)
# Vitis HLS pipelines a loop whose inner loops total at most this many iterations (config_compile
# -pipeline_loops default): the pe's read and write loops are then unrolled and overlap
HLS_PIPELINE_LOOPS = 64


def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _shape(model, tensor):
    """(C, H, W) of a 4D tensor, (F, 1, 1) of a 2D one."""
    s = model.get_tensor_shape(tensor)
    return tuple(s[1:]) if len(s) == 4 else (s[-1], 1, 1)


def _row(actor, node, cycles, macs=0, lanes=0):
    return {"actor": actor, "node": node.name, "op": node.op_type, "cycles": int(cycles),
            "macs": int(macs), "lanes": int(lanes)}


def actor_cycles(model, lanes=None):
    """One row per actor: cycles per image, MACs per image, parallel MACs.

    `lanes` maps a Conv or Gemm name to its parallel MACs P; missing names stay fully unrolled.
    """
    lanes = lanes or {}
    rows = []
    for node in model.graph.node:
        op = node.op_type
        if op in ("Conv", "MaxPool"):
            ci, h, w = _shape(model, node.input[0])
            co, ho, wo = _shape(model, node.output[0])
            a = _attrs(node)
            kh, kw = a["kernel_shape"]
            pads = a.get("pads", [0, 0, 0, 0])
            window = kh * kw * ci if op == "Conv" else kh * kw * co
            padded_in = (h + pads[0] + pads[2]) * (w + pads[1] + pads[3]) * ci
            lb_name = node.name.replace("MaxPool", "mp")      # the MaxPool writer names it line_buffer_mp_<N>
            rows.append(_row("line_buffer_" + lb_name, node, padded_in + ho * wo * window))
            if op == "MaxPool":
                rows.append(_row(node.name, node, ho * wo * window))
                continue
            cog = co // a.get("group", 1)
            p = lanes.get(node.name, cog)
            assert cog % p == 0, f"{node.name}: {p} lanes do not divide Co/group = {cog}"
            replay = cog // p
            rows.append(_row("weight_" + node.name, node, ho * wo * window * replay))
            rows.append(_row("bias_" + node.name, node, ho * wo))
            reads = window * replay
            per_pixel = max(reads, co) if reads + co <= HLS_PIPELINE_LOOPS else reads + co + PE_PIXEL_OVERHEAD
            rows.append(_row("pe_" + node.name, node, ho * wo * per_pixel, macs=ho * wo * window * cog, lanes=p))
        elif op == "Gemm":
            ci = math.prod(_shape(model, node.input[0]))
            co = math.prod(_shape(model, node.output[0]))
            p = lanes.get(node.name, co)
            assert co % p == 0, f"{node.name}: {p} lanes do not divide {co} outputs"
            rows.append(_row(node.name, node, ci * (co // p) + 2 * co, macs=ci * co, lanes=p))
        elif op == "GlobalAveragePool":
            c, h, w = _shape(model, node.input[0])
            rows.append(_row(node.name, node, h * w * c + c))
        elif op in ("Relu", "BatchNormalization", "Sigmoid", "Add"):
            rows.append(_row(node.name, node, math.prod(_shape(model, node.output[0]))))
        elif op == "Concat":
            rows.append(_row(node.name, node, sum(math.prod(_shape(model, t)) for t in node.input)))
    return rows


def report(rows, clock_mhz=100):
    """Table of the actors, slowest first, and the throughput the slowest one allows."""
    rows = sorted(rows, key=lambda r: -r["cycles"])
    period = rows[0]["cycles"]
    lines = [f"{'actor':32} {'cycles':>10} {'MACs':>12} {'lanes':>6}"]
    lines += [f"{r['actor']:32} {r['cycles']:>10} {r['macs']:>12} {r['lanes']:>6}" for r in rows]
    lines.append(f"slowest actor {rows[0]['actor']}: {period} cycles per image, "
                 f"{clock_mhz * 1e6 / period:.0f} images/s at {clock_mhz} MHz, "
                 f"{sum(r['lanes'] for r in rows)} parallel MACs")
    return "\n".join(lines)
