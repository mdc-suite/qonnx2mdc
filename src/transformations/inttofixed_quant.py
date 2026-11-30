# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

import numpy as np
import qonnx.core.onnx_exec as oxe
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper as mw
from qonnx.transformation.base import Transformation
from qonnx.custom_op.registry import getCustomOp
from qonnx.core.datatype import FixedPointType
from math import floor, log2


def fixed_point_type(scale, bits, signed=True):
    """ap_fixed type (and its fractional bits) that holds every value of a Quant.

    The step is the power of two at or above the scale, so the whole Quant range
    fits; a scale that is not a power of two loses at most one bit of resolution.
    ap_fixed is signed, so an unsigned Quant gets one more bit for the sign.
    """
    tot_width = int(bits) + (0 if signed else 1)
    # small margin: a power-of-two scale stored as float32 must keep its exact exponent.
    # No upper limit: a small scale gives more fractional bits than total bits, i.e. a
    # negative integer width (ap_fixed<4,-2> has step 2^-6), which ap_fixed supports.
    fract_width = floor(log2(1 / float(np.max(scale))) + 1e-6)
    return FixedPointType(tot_width, tot_width - fract_width), fract_width


def quant_type(model, node):
    """ap_fixed type (and its fractional bits) of what a Quant or BipolarQuant node writes."""
    scale = model.get_initializer(node.input[1])
    if node.op_type == "BipolarQuant":
        # no bit-width input: the values are -scale and +scale, which need two signed bits
        return fixed_point_type(scale, 2, True)
    return fixed_point_type(scale, model.get_initializer(node.input[3]), getCustomOp(node).get_nodeattr("signed"))


class IntToFixedQuant(Transformation):
    "Convert the annotation of the Quant layer from Int to Fixed"
    
    def __init__(self):
        super().__init__()
        self.applied = False  # Avoid reapplying transformation

    def apply(self, model):
        graph = model.graph
        node_ind = 0
        
        graph_modified = False
        for n in graph.node:
            node_ind += 1
            if n.op_type == "Quant" or n.op_type == "BipolarQuant":
                if n.op_type == "Quant":
                    # weight Quants are already folded by value, so these quantize activations
                    # in hardware, where the types round half to even and saturate at the full range
                    q = getCustomOp(n)
                    if q.get_nodeattr("rounding_mode").upper() != "ROUND":
                        raise NotImplementedError(
                            f"{n.name}: rounding_mode {q.get_nodeattr('rounding_mode')} is not supported, "
                            "the hardware rounds half to even (ROUND)")
                    if q.get_nodeattr("narrow"):
                        raise NotImplementedError(
                            f"{n.name}: narrow range is not supported on activations, "
                            "the hardware saturates at the full range")
                ap_fixed_type, _ = quant_type(model, n)
                model.set_tensor_datatype(n.output[0], ap_fixed_type)
                graph_modified = True


        return model, False
