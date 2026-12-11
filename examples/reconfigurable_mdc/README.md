# Two networks, one reconfigurable accelerator

[MDC](https://mdc-suite.github.io/) merges several dataflow networks into one datapath: the actors the
networks have in common are instantiated once, and switching boxes select which network runs. This example
builds two MNIST CNNs that share all their layers but one, so that most of the hardware is shared.

Network A is the CNN of [`../mnist_qkeras`](../mnist_qkeras) with 8-bit weights. Network B starts from A's
weights, moves the second convolution to 4-bit weights, and fine-tunes only that layer, the others frozen.

Needs `pip install -r requirements-examples.txt`, and for the check `g++`, `make` and the Vitis HLS headers
(`export VITIS_INCLUDE=<Vitis_HLS>/include`).

```bash
cd examples/reconfigurable_mdc
python train.py                          # model_a.onnx, model_b.onnx, test_images.npy, test_labels.npy

cd ../../src
for n in a b; do
    python qonnx2mdc.py ../examples/reconfigurable_mdc/model_$n.onnx ../examples/reconfigurable_mdc/out_$n
    python verify.py ../examples/reconfigurable_mdc/model_$n.onnx ../examples/reconfigurable_mdc/out_$n \
           --inputs ../examples/reconfigurable_mdc/test_images.npy --labels ../examples/reconfigurable_mdc/test_labels.npy
done
diff -rq ../examples/reconfigurable_mdc/out_a/example_output/CAL ../examples/reconfigurable_mdc/out_b/example_output/CAL
```

A run of this example printed top-1 accuracy 99.5 % for A and 99.0 % for B, equal on the hardware and in
QONNX, with no word left on the streams. The `diff` lists only the actors of the changed layer
(`pe_Conv_1`, `weight_Conv_1`, `bias_Conv_1`) and the ReLU after it (`Relu_1`, whose input type changed);
every other actor is identical in the two networks.

The two `CAL/` folders, with their `XDF_file.xdf` networks, are the input of MDC's multi-dataflow composer,
which builds the reconfigurable datapath. See the [MDC documentation](https://mdc-suite.github.io/).
