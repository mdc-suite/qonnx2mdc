# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
from qonnx.transformation.base import Transformation
from qonnx.transformation.quant_constant_folding import FoldTransposeIntoQuantInit
from qonnx2mdc.transformations.fold_quant_weights import FoldQuantWeights
from qonnx2mdc.transformations.matmul_to_gemm import MatMul_to_Gemm
from qonnx2mdc.transformations.remove_transpose import RemoveTranspose
from qonnx2mdc.transformations.remove_reshape import RemoveReshape
from qonnx2mdc.transformations.remove_identity import RemoveIdentityOperations
from qonnx2mdc.transformations.remove_flatten import RemoveFlatten
from qonnx2mdc.transformations.remove_squeeze import RemoveSqueeze
from qonnx2mdc.transformations.foldaddintoconv import FoldAddIntoConv
from qonnx2mdc.transformations.inttofixed_quant import IntToFixedQuant
from qonnx.transformation.infer_shapes import InferShapes
from qonnx2mdc.transformations.set_4d_shape import Set4D
from qonnx2mdc.transformations.fold_input_quant import FoldInputQuant
from qonnx2mdc.transformations.reduce_mean_to_gap import ReduceMeanToGAP
from qonnx2mdc.transformations.flatten_weights_to_hwc import FlattenWeightsToHWC

import re

import onnx
from qonnx.transformation.general import GiveUniqueNodeNames

class Converter_qonnx(Transformation):
    
    def __init__(
        self
    ):
        super().__init__()
        

    def apply(self, model):
        
        
        
        # some exporters (Brevitas) leave intermediate shapes undeclared; the passes below need them
        model = model.transform(InferShapes())
        # the writers need names of the form <Op>_<number> (type_tag in writers/HLSWriter.py). PyTorch exports
        # use others (/block/0/Conv, or node_Conv_214 with the newer exporter): rename all to Conv_0, Conv_1, ...
        if not all(re.fullmatch(r"[A-Za-z]+_[0-9]+", n.name) for n in model.graph.node):
            model = model.transform(GiveUniqueNodeNames())
        model = model.transform(FlattenWeightsToHWC())    # before the Flatten and Reshape are removed
        model = model.transform(ReduceMeanToGAP())
        model = model.transform(RemoveSqueeze())
        model = model.transform(RemoveReshape())
        model = model.transform(FoldTransposeIntoQuantInit())
        model = model.transform(RemoveTranspose())
        
        model = model.transform(FoldAddIntoConv())
        
        
        model = model.transform(FoldQuantWeights())
        model = model.transform(IntToFixedQuant())
        model = model.transform(FoldInputQuant())
        model = model.transform(MatMul_to_Gemm())
        model = model.transform(RemoveIdentityOperations())
        model = model.transform(RemoveFlatten())
        model = model.transform(Set4D())
        model = model.transform(InferShapes())
        
        
        

        return model, False