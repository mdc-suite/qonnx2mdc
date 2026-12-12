# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
import copy

import numpy as np
from qonnx.transformation.base import Transformation
from qonnx.transformation.infer_shapes import InferShapes


class FlattenWeightsToHWC(Transformation):
    """Reorder the weights of a MatMul or Gemm that reads a flattened NCHW feature map.

    The hardware streams a feature map pixel by pixel, channels fastest (HWC order), and the Flatten or
    Reshape before a MatMul/Gemm is removed later, so the Gemm receives its inputs in HWC order. An NCHW
    model (PyTorch, Brevitas) flattens in CHW order, so its weight rows are permuted here from CHW to HWC.
    A Keras model flattens after a Transpose to NHWC: its weights already follow the stream, nothing changes.
    Runs first in the frontend, while the Flatten/Reshape and its 4D input are still in the graph."""

    def apply(self, model):
        shapes = None
        for node in list(model.graph.node):
            if node.op_type not in ("Flatten", "Reshape"):
                continue
            shape = model.get_tensor_shape(node.input[0])
            if shape is None:
                if shapes is None:
                    shapes = copy.deepcopy(model).transform(InferShapes())
                shape = shapes.get_tensor_shape(node.input[0])
            if shape is None or len(shape) != 4 or shape[2] * shape[3] == 1:
                continue
            producer = model.find_producer(node.input[0])
            if producer is not None and producer.op_type == "Transpose":
                continue                    # Keras pattern: the flattened tensor is already NHWC
            _, c, h, w = shape
            consumer = self._dense_consumer(model, node.output[0])
            if consumer is None:
                continue
            axis = 1 if consumer.op_type == "Gemm" and any(a.name == "transB" and a.i for a in consumer.attribute) else 0
            name = self._weight_initializer(model, consumer.input[1], consumer, axis)
            weights = model.get_initializer(name)
            if weights.shape[axis] != c * h * w:
                raise NotImplementedError(f"{consumer.name}: {weights.shape[axis]} weight rows for a flattened "
                                          f"[{c}, {h}, {w}] input")
            # row of the HWC stream position (h, w, c) = row c*H*W + h*W + w of the CHW flatten
            order = np.arange(c * h * w).reshape(c, h, w).transpose(1, 2, 0).ravel()
            model.set_initializer(name, np.take(weights, order, axis=axis))
        return model, False

    @staticmethod
    def _dense_consumer(model, tensor):
        """The MatMul or Gemm that reads `tensor` as its data input, through Quant nodes."""
        while True:
            consumers = model.find_consumers(tensor) or []
            if len(consumers) != 1:
                return None
            node = consumers[0]
            if node.op_type in ("Quant", "BipolarQuant") and node.input[0] == tensor:
                tensor = node.output[0]
            elif node.op_type in ("MatMul", "Gemm") and node.input[0] == tensor:
                return node
            else:
                return None

    @staticmethod
    def _weight_initializer(model, tensor, consumer, axis):
        """The initializer behind the weight input, through Quant nodes; refused when it is shared or reached
        through another node (reordering it would then change something else or be wrong)."""
        while model.get_initializer(tensor) is None:
            producer = model.find_producer(tensor)
            if producer is None or producer.op_type not in ("Quant", "BipolarQuant"):
                raise NotImplementedError(f"{consumer.name}: weights reached through "
                                          f"{producer.op_type if producer else 'a graph input'}, cannot reorder "
                                          "them for the flattened NCHW input")
            scale = model.get_initializer(producer.input[1])
            if scale is not None and scale.ndim > axis and scale.shape[axis] > 1:
                raise NotImplementedError(f"{consumer.name}: a scale per weight row, cannot reorder the rows")
            tensor = producer.input[0]
        if len(model.find_consumers(tensor) or []) != 1:
            raise NotImplementedError(f"{consumer.name}: weight {tensor} is shared, cannot reorder it")
        return tensor
