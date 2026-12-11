# Depthwise-separable residual CNN from Brevitas

A PyTorch network with the building blocks of mobile CNNs: a 3x3 stem, a residual block (depthwise 3x3,
pointwise 1x1, Add), two stride-2 depthwise-separable blocks, global average pooling and a linear classifier,
8-bit weights and activations with power-of-two scales. It is trained with Brevitas, exported to QONNX as it
comes out of `export_qonnx` (no cleanup step), and generated as a parallel design.

Needs PyTorch, torchvision and Brevitas for `train.py`, `requirements.txt` for the rest, and for the check
`g++`, `make` and the Vitis HLS headers (`export VITIS_INCLUDE=<Vitis_HLS>/include`).

```bash
cd examples/residual_brevitas
python train.py                          # model.onnx, test_images.npy, test_labels.npy (about 30 s on a GPU)

cd ../../src
python qonnx2mdc.py ../examples/residual_brevitas/model.onnx ../examples/residual_brevitas/out \
       --parallel --target-fps 5000
python verify.py ../examples/residual_brevitas/model.onnx ../examples/residual_brevitas/out \
       --inputs ../examples/residual_brevitas/test_images.npy --labels ../examples/residual_brevitas/test_labels.npy
```

A run of this example printed:

```
inputs: 200  max |hardware - QONNX|: 0.09534 (0.49% of the output range)  same argmax: 100.0%  words left: 0
top-1 accuracy: hardware 97.0%, QONNX 97.0%
```

The small difference comes from the fixed-point types of the folded BatchNorm parameters and of the float
bias of the classifier; the output of the QONNX model is computed in floating point.
