# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

import numpy as np
import qonnx.core.onnx_exec as oxe
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper as mw
from qonnx.transformation.base import Transformation




class Set4D(Transformation):
    """Keep 4D (N, C, H, W) shapes through the layers whose shape the hardware writers read."""

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type in ("Relu", "Quant"):
                # elementwise: the output has the input shape
                model.set_tensor_shape(node.output[0], model.get_tensor_shape(node.input[0]))

            elif node.op_type == "GlobalAveragePool":
                output_shape = model.get_tensor_shape(node.output[0])
                if len(output_shape) < 4:
                    model.set_tensor_shape(node.output[0], output_shape + [1])

            elif node.op_type == "MaxPool":
                input_shape = model.get_tensor_shape(node.input[0])
                if input_shape is None or len(input_shape) < 4:
                    continue
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                kernel = attrs["kernel_shape"]
                strides = attrs.get("strides", [1, 1])                 # ONNX defaults
                pads = attrs.get("pads", [0, 0, 0, 0])
                new_shape = list(input_shape)
                for i in (0, 1):
                    new_shape[2 + i] = (input_shape[2 + i] + pads[i] + pads[i + 2] - kernel[i]) // strides[i] + 1
                model.set_tensor_shape(node.output[0], new_shape)

        return model, False
