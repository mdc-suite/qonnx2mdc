# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from qonnx.transformation.base import Transformation

from qonnx2mdc.transformations.remove_identity import bypass_node


class RemoveReshape(Transformation):
    """Remove Reshape nodes: the hardware streams the values in the same order whatever the
    shape (a Reshape used as a flatten is free). The remaining tensor takes the Reshape output
    shape, so the layer after it sees the shape it expects."""

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type == "Reshape":
                bypass_node(model, node, keep_input_shape=False)
        return model, False
