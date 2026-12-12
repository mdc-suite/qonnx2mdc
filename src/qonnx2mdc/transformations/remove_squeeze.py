# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from qonnx.transformation.base import Transformation

from qonnx2mdc.transformations.remove_identity import bypass_node


class RemoveSqueeze(Transformation):
    """Remove Squeeze and Unsqueeze; the remaining tensor keeps the larger of the two shapes."""

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type in ("Squeeze", "Unsqueeze"):
                bypass_node(model, node, keep_input_shape=node.op_type == "Squeeze")
        return model, False
