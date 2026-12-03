# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from onnx import helper
from qonnx.transformation.base import Transformation


class ReduceMeanToGAP(Transformation):
    """Turn a ReduceMean over the two spatial axes of a 4D tensor, with keepdims = 1, into GlobalAveragePool.

    Brevitas exports torch.mean(x, (2, 3), keepdim=True) and some adaptive average pools this way. The axes are
    an attribute up to opset 17 and a constant input from opset 18. Any other ReduceMean is left alone (the
    backend then reports it as unsupported)."""

    def apply(self, model):
        names = {n.name for n in model.graph.node}
        count = 0
        for node in list(model.graph.node):
            if node.op_type != "ReduceMean":
                continue
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            axes = attrs.get("axes")
            if axes is None and len(node.input) > 1 and node.input[1]:
                init = model.get_initializer(node.input[1])
                axes = None if init is None else [int(a) for a in init]
            shape = model.get_tensor_shape(node.input[0])
            if axes is None or shape is None or len(shape) != 4 or attrs.get("keepdims", 1) != 1:
                continue
            if sorted(a % 4 for a in axes) != [2, 3]:
                continue
            while "GlobalAveragePool_" + str(count) in names:
                count += 1
            name = "GlobalAveragePool_" + str(count)
            names.add(name)
            gap = helper.make_node("GlobalAveragePool", [node.input[0]], [node.output[0]], name=name)
            index = list(model.graph.node).index(node)
            model.graph.node.remove(node)
            model.graph.node.insert(index, gap)
        return model, False
