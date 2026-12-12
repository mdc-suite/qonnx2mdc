# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from qonnx.core.modelwrapper import ModelWrapper as mw
from qonnx.transformation.base import Transformation


class FoldInputQuant(Transformation):
    """Fold a Quant that reads the network input into the input type.

    The host sends data already quantised, so the Quant is removed, its readers
    take the network input directly and the input gets the Quant fixed-point type.
    Run after IntToFixedQuant, which gives the Quant output its fixed-point type.
    """

    def apply(self, model):
        wrap = mw(model)
        net_input = wrap.graph.input[0].name

        for node in list(wrap.graph.node):
            if node.op_type == "Quant" and node.input[0] == net_input:
                dtype = wrap.get_tensor_datatype(node.output[0])
                for consumer in wrap.find_consumers(node.output[0]) or []:
                    for i, name in enumerate(consumer.input):
                        if name == node.output[0]:
                            consumer.input[i] = net_input
                wrap.graph.node.remove(node)
                wrap.set_tensor_datatype(net_input, dtype)

        return model, False
