# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from qonnx.transformation.base import Transformation

from qonnx2mdc.transformations.remove_identity import bypass_node


class RemoveFlatten(Transformation):
    """The hardware streams values in one order whatever the shape, so a Flatten is removed;
    the remaining tensor keeps the 4D shape of the Flatten input."""

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type == "Flatten":
                bypass_node(model, node)
        return model, False
