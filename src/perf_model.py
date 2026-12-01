# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)

"""Cycle model of the generated dataflow: cycles per image of every actor, and the slowest one.

Every actor is a stage of a streaming pipeline, so the network runs at one image every
`period` cycles, where `period` is the cycles of the slowest actor. The counts below are the
trip counts of the loops in each writer's template (one stream access per cycle):

  Conv line buffer  reads every (padded) input position (Ci values plus an overhead), then writes
                    a K*K*Ci window per output pixel
  Conv weight       one weight item per input value of the window, per output pixel
  Conv bias         one bias item per output pixel
  Conv pe           per output pixel: K*K*Ci reads, each feeding Co/group MACs, then Co writes.
                    When both loops have at most HLS_PIPELINE_LOOPS iterations, HLS unrolls them and
                    pipelines the pixel loop: max(reads, writes) cycles per pixel, but reads x lanes
                    multipliers instead of lanes
  Gemm              Ci reads (Co MACs each), Co bias loads and Co writes; weights are in the actor
  MaxPool           line buffer as for a Conv; the pe reads K*K values per output
  GAP               reads H*W*C, writes C
  Relu, BN, Sigmoid, Add   one cycle per output value; Concat one per input value

`lanes` is the number of output channels a pe computes in parallel for one input value; today it is
Co/group (fully unrolled). With folding (P lanes, P divides Co/group) each window value is replayed
(Co/group) / P times, and the pe and weight cycles grow by that factor. `mults` is the number of
multipliers HLS builds: lanes, or reads x lanes when it unrolls the window (see above).

Checked on the csynth reports of a MobileNetV2 (MNIST, current templates): the 17 pes within 0.7 %
(PE_PIXEL_OVERHEAD more cycles per output pixel), the other actors within a few cycles; the unrolled
window was confirmed on four small pes (reads/writes 27/32, 36/32, 40/20, 48/20). The line buffers
have no csynth latency (while loop); their overheads come from Verilog cosim of six line buffers
(within 2.2 %).
"""
import math

from onnx import helper

PE_PIXEL_OVERHEAD = 13    # cycles per output pixel of a Conv pe on top of its reads and writes (csynth)
# Vitis HLS unrolls loops of at most this many iterations and pipelines the loop around them
# (config_compile -pipeline_loops default)
HLS_PIPELINE_LOOPS = 64
CLOCK_MHZ = 100           # the 10 ns clock of the TCL writer
# line buffer, from Verilog cosim of 6 line buffers (16 to 144 channels, 1x1, 2x2 and 3x3, stride 1 and 2):
# reading one input position takes Ci cycles plus LB_READ_OVERHEAD; when Ci <= HLS_PIPELINE_LOOPS a Conv
# line buffer unrolls the channel loop and HLS pipelines the outer while loop instead, which is entered
# again for every output pixel and costs LB_READ_OVERHEAD_PIPELINED; writing a window costs LB_WRITE_OVERHEAD
LB_READ_OVERHEAD = 6
LB_READ_OVERHEAD_PIPELINED = 25
LB_WRITE_OVERHEAD = 3


def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _shape(model, tensor):
    """(C, H, W) of a 4D tensor, (F, 1, 1) of a 2D one."""
    s = model.get_tensor_shape(tensor)
    return tuple(s[1:]) if len(s) == 4 else (s[-1], 1, 1)


def _row(actor, node, cycles, macs=0, lanes=0, mults=None, folds=False):
    """`folds`: the cycles of this actor depend on the lanes of its pe."""
    return {"actor": actor, "node": node.name, "op": node.op_type, "cycles": int(cycles),
            "macs": int(macs), "lanes": int(lanes), "mults": int(lanes if mults is None else mults),
            "folds": folds}


def max_lanes(model, node):
    """Parallel MACs of a fully unrolled Conv (Co/group) or Gemm (outputs) pe."""
    if node.op_type == "Conv":
        return _shape(model, node.output[0])[0] // _attrs(node).get("group", 1)
    return math.prod(_shape(model, node.output[0]))


def _node_rows(model, node, p=None):
    """Rows of the actors of one node; `p` lanes for a Conv or Gemm pe (None: fully unrolled)."""
    op = node.op_type
    if op in ("Conv", "Gemm"):
        p = p or max_lanes(model, node)
        assert max_lanes(model, node) % p == 0, f"{node.name}: {p} lanes do not divide {max_lanes(model, node)}"
    if op in ("Conv", "MaxPool"):
        ci, h, w = _shape(model, node.input[0])
        co, ho, wo = _shape(model, node.output[0])
        a = _attrs(node)
        kh, kw = a["kernel_shape"]
        pads = a.get("pads", [0, 0, 0, 0])
        window = kh * kw * ci if op == "Conv" else kh * kw * co
        positions = (h + pads[0] + pads[2]) * (w + pads[1] + pads[3])
        # the MaxPool read loop has its own pipeline pragma, so only the Conv one is unrolled
        read = LB_READ_OVERHEAD_PIPELINED if op == "Conv" and ci <= HLS_PIPELINE_LOOPS else LB_READ_OVERHEAD
        lb_name = node.name.replace("MaxPool", "mp")      # the MaxPool writer names it line_buffer_mp_<N>
        rows = [_row("line_buffer_" + lb_name, node,
                     positions * (ci + read) + ho * wo * (window + LB_WRITE_OVERHEAD))]
        if op == "MaxPool":
            return rows + [_row(node.name, node, ho * wo * window)]
        cog = max_lanes(model, node)
        replay = cog // p
        reads = window * replay
        unrolled = max(reads, co) <= HLS_PIPELINE_LOOPS
        per_pixel = max(reads, co) if unrolled else reads + co + PE_PIXEL_OVERHEAD
        return rows + [_row("weight_" + node.name, node, ho * wo * reads, folds=True),
                       _row("bias_" + node.name, node, ho * wo),
                       _row("pe_" + node.name, node, ho * wo * per_pixel, macs=ho * wo * window * cog, lanes=p,
                            mults=reads * p if unrolled else p, folds=True)]
    if op == "Gemm":
        ci = math.prod(_shape(model, node.input[0]))
        co = max_lanes(model, node)
        return [_row(node.name, node, ci * (co // p) + 2 * co, macs=ci * co, lanes=p, folds=True)]
    if op == "GlobalAveragePool":
        c, h, w = _shape(model, node.input[0])
        return [_row(node.name, node, h * w * c + c)]
    if op in ("Relu", "BatchNormalization", "Sigmoid", "Add"):
        return [_row(node.name, node, math.prod(_shape(model, node.output[0])))]
    if op == "Concat":
        return [_row(node.name, node, sum(math.prod(_shape(model, t)) for t in node.input))]
    return []


def actor_cycles(model, lanes=None):
    """One row per actor: cycles per image, MACs per image, parallel MACs.

    `lanes` maps a Conv or Gemm name to its parallel MACs P; missing names stay fully unrolled.
    """
    lanes = lanes or {}
    return [r for node in model.graph.node for r in _node_rows(model, node, lanes.get(node.name))]


def choose_lanes(model, period=None):
    """Lanes for each Conv and Gemm pe: the fewest multipliers (then the fewest lanes) that keep its
    actors within `period` cycles per image.

    Default period: the slowest actor with every pe fully unrolled, since folding only slows a pe
    down. A pe that cannot reach the period even fully unrolled stays fully unrolled.
    """
    if period is None:
        period = max(r["cycles"] for r in actor_cycles(model))
    lanes = {}
    for node in model.graph.node:
        if node.op_type not in ("Conv", "Gemm"):
            continue
        full = max_lanes(model, node)
        fits = []
        for p in range(1, full + 1):
            rows = _node_rows(model, node, p) if full % p == 0 else []
            if rows and all(r["cycles"] <= period for r in rows if r["folds"]):
                fits.append((sum(r["mults"] for r in rows), p))
        lanes[node.name] = min(fits)[1] if fits else full
    return lanes


def skip_fifo_depths(model, default=64):
    """FIFO depth of the skip input of every Add whose other input comes from a branch of the
    same tensor (a residual): {(add name, skip tensor name): depth}.

    While the branch fills its line buffers, the skip FIFO holds the skip tensor. Bound, in pixels
    of the skip tensor: K_h full padded rows per line buffer with K_h > 1 on the branch, plus one
    pixel per actor. Times its channels, rounded up to a power of two (fifo_gen needs one), at least
    `default` (the MDC default).
    """
    producer = {o: n for n in model.graph.node for o in n.output}
    consumers = {}
    for n in model.graph.node:
        for t in n.input:
            consumers[t] = consumers.get(t, 0) + 1
    depths = {}
    for add in (n for n in model.graph.node if n.op_type == "Add"):
        for i, skip in enumerate(add.input):
            other = add.input[1 - i] if len(add.input) == 2 else None
            if other is None or consumers.get(skip, 0) < 2:
                continue
            pixels, t = 0, other
            while t != skip and t in producer:
                node = producer[t]
                if node.op_type in ("Conv", "MaxPool") and _attrs(node)["kernel_shape"][0] > 1:
                    _, h, w = _shape(model, node.input[0])
                    kh = _attrs(node)["kernel_shape"][0]
                    pads = _attrs(node).get("pads", [0, 0, 0, 0])
                    pixels += kh * (w + pads[1] + pads[3])
                pixels += 1
                t = node.input[0]
            if t != skip:
                continue  # the other input does not branch from the skip tensor
            values = pixels * _shape(model, skip)[0]
            depths[(add.name, skip)] = max(default, 1 << (values - 1).bit_length())
    return depths


def report(rows, clock_mhz=CLOCK_MHZ):
    """Table of the actors, slowest first, and the throughput the slowest one allows."""
    rows = sorted(rows, key=lambda r: -r["cycles"])
    period = rows[0]["cycles"]
    lines = [f"{'actor':32} {'cycles':>10} {'MACs':>12} {'lanes':>6} {'mults':>6}"]
    lines += [f"{r['actor']:32} {r['cycles']:>10} {r['macs']:>12} {r['lanes']:>6} {r['mults']:>6}" for r in rows]
    lines.append(f"slowest actor {rows[0]['actor']}: {period} cycles per image, "
                 f"{clock_mhz * 1e6 / period:.0f} images/s at {clock_mhz} MHz, "
                 f"{sum(r['mults'] for r in rows)} multipliers")
    return "\n".join(lines)
