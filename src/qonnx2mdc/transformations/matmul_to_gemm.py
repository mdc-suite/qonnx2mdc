# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

import numpy as np
import qonnx.core.onnx_exec as oxe
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper as mw
from qonnx.transformation.base import Transformation


class MatMul_to_Gemm(Transformation):
    """Turn MatMul (constant weights) followed by an Add of a constant into one Gemm.

    The Gemm takes the place of the MatMul in the graph and the Add output tensor.
    An Add whose other input is not a constant (a residual sum) is left alone."""

    def apply(self, model):
        names = {n.name for n in model.graph.node}
        count = sum(1 for n in model.graph.node if n.op_type == "Gemm")

        for node in list(model.graph.node):
            if node.op_type != "MatMul" or model.get_initializer(node.input[1]) is None:
                continue
            consumers = model.find_consumers(node.output[0]) or []
            if len(consumers) != 1 or consumers[0].op_type != "Add":
                continue
            add = consumers[0]
            other = [i for i in add.input if i != node.output[0]]
            if len(other) != 1 or model.get_initializer(other[0]) is None:
                continue

            while "Gemm_" + str(count) in names:
                count += 1
            name = "Gemm_" + str(count)
            names.add(name)
            gemm = helper.make_node("Gemm", [node.input[0], node.input[1], other[0]], [add.output[0]], name=name)

            index = list(model.graph.node).index(node)
            model.graph.node.remove(node)
            model.graph.node.remove(add)
            model.graph.node.insert(index, gemm)

        return model, False
