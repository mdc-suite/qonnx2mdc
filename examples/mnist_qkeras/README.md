# MNIST CNN from QKeras

A small quantized CNN (two 3x3 convolutions with 8-bit weights and activations, max pooling, a dense
classifier) trained with QKeras, exported to QONNX, turned into an accelerator and checked against QONNX.

Needs `pip install -r requirements-examples.txt`, and for the check `g++`, `make` and the Vitis HLS headers
(`export VITIS_INCLUDE=<Vitis_HLS>/include`).

```bash
cd examples/mnist_qkeras
python train.py                          # model.onnx, test_images.npy, test_labels.npy (about 10 s)

cd ../../src
python qonnx2mdc.py ../examples/mnist_qkeras/model.onnx ../examples/mnist_qkeras/out
python verify.py ../examples/mnist_qkeras/model.onnx ../examples/mnist_qkeras/out \
       --inputs ../examples/mnist_qkeras/test_images.npy --labels ../examples/mnist_qkeras/test_labels.npy
```

`verify.py` runs the 200 test images through the generated C++ dataflow network and through the QONNX
executor. A run of this example printed (the accuracy changes a little from one training run to the next):

```
inputs: 200  max |hardware - QONNX|: 0.03784 (0.12% of the output range)  same argmax: 100.0%  words left: 0
top-1 accuracy: hardware 98.0%, QONNX 98.0%
```

The same model as a parallel design (several channels per stream word, several outputs per cycle), sized for
20 000 images/s at 200 MHz:

```bash
python qonnx2mdc.py ../examples/mnist_qkeras/model.onnx ../examples/mnist_qkeras/out_parallel \
       --parallel --target-fps 20000 --clock-mhz 200
```

`out*/example_output/perf_report.txt` lists the cycles per image and the multipliers of every actor;
`Cpp/TCL_file.tcl` synthesizes every actor with Vitis HLS, and `CAL/` holds the MDC network.
