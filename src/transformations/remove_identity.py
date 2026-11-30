# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Federico Manca (<name>.<surname>@unica.it)

from qonnx.transformation.base import Transformation


def bypass_node(model, node, keep_input_shape=True):
    """Remove a node with one data input that does not change the values (Identity, Flatten,
    Squeeze, Unsqueeze): every reader of its output reads its input instead, at the same port.
    If its output is a network output, the node before it writes that output directly.
    The remaining tensor gets the shape of the node input (or output, if keep_input_shape is False)."""
    src, dst = node.input[0], node.output[0]
    shape = model.get_tensor_shape(src if keep_input_shape else dst)
    if dst in [o.name for o in model.graph.output]:
        producer = model.find_producer(src)
        if producer is None:
            raise ValueError(f"{node.name} connects the network input to the network output")
        for consumer in model.find_consumers(src) or []:      # other readers follow the rename
            for i, name in enumerate(consumer.input):
                if name == src and consumer is not node:
                    consumer.input[i] = dst
        producer.output[list(producer.output).index(src)] = dst
        kept = dst
    else:
        for consumer in model.find_consumers(dst) or []:
            for i, name in enumerate(consumer.input):
                if name == dst:
                    consumer.input[i] = src
        kept = src
    model.graph.node.remove(node)
    if shape is not None:
        model.set_tensor_shape(kept, shape)


class RemoveIdentityOperations(Transformation):

    def apply(self, model):
        for node in list(model.graph.node):
            if node.op_type == "Identity":
                bypass_node(model, node)
        return model, False
