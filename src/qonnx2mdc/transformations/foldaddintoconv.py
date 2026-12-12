# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

import numpy as np
import qonnx.core.onnx_exec as oxe
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper as mw
from qonnx.transformation.base import Transformation

class FoldAddIntoConv(Transformation):
    """Fold a Conv followed by an Add of a constant into the Conv bias.

    The Conv keeps its name and its place in the graph and takes the Add output tensor.
    The constant must be a scalar or one value per output channel; it is added to the
    existing bias, if any."""

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type != "Conv":
                continue
            weights = model.get_initializer(node.input[1])
            channels = weights.shape[0] if weights is not None else model.get_tensor_shape(node.input[1])[0]
            for successor in model.find_direct_successors(node) or []:
                # fold only a constant Add (a bias); a residual Add sums two feature maps
                other = [i for i in successor.input if i != node.output[0]]
                if successor.op_type != "Add" or len(other) != 1:
                    continue
                const = model.get_initializer(other[0])
                if const is None or const.size not in (1, channels):
                    continue
                if len(model.find_consumers(node.output[0]) or []) > 1:
                    break                      # the Conv output is also read without the bias
                old_bias = model.get_initializer(node.input[2]) if len(node.input) > 2 and node.input[2] else 0
                if old_bias is None:
                    break                      # the existing bias is not a constant yet

                bias = np.broadcast_to(np.asarray(const, dtype=np.float32).reshape(-1), (channels,)) + old_bias
                bias_name = node.name + "_bias"
                model.set_initializer(bias_name, bias)
                if len(node.input) > 2:
                    node.input[2] = bias_name
                else:
                    node.input.append(bias_name)

                shape = model.get_tensor_shape(node.output[0])
                node.output[0] = successor.output[0]
                if shape is not None:
                    model.set_tensor_shape(node.output[0], shape)
                model.graph.node.remove(successor)
                break

        return model, False
