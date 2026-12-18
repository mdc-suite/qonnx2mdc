# Examples

Each example trains a small quantized network, exports it to QONNX, generates the accelerator with
the `qonnx2mdc` command, and checks the generated design against the QONNX model with `qonnx2mdc-verify`.

| Example | Front end | What it shows |
|---|---|---|
| [`mnist_qkeras/tutorial.ipynb`](mnist_qkeras/tutorial.ipynb) | QKeras | Notebook tutorial: the whole flow step by step, with the generated files explained |
| [`mnist_qkeras`](mnist_qkeras) | QKeras | The basic flow on a CNN, folded and parallel designs |
| [`residual_brevitas`](residual_brevitas) | Brevitas (PyTorch) | Depthwise-separable and residual layers, a raw PyTorch export, a throughput target |
| [`reconfigurable_mdc`](reconfigurable_mdc) | QKeras | Two networks sharing layers, merged by MDC into one reconfigurable accelerator |

The scripts need `pip install -r requirements-examples.txt` (QKeras examples) or PyTorch, torchvision and
Brevitas (Brevitas example). `qonnx2mdc-verify` needs `g++`, `make` and the Vitis HLS headers
(`export VITIS_INCLUDE=<Vitis_HLS>/include`).
