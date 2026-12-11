# Examples

Each example trains a small quantized network, exports it to QONNX, generates the accelerator with
`qonnx2mdc.py`, and checks the generated design against the QONNX model with `verify.py`.

| Example | Front end | What it shows |
|---|---|---|
| [`mnist_qkeras`](mnist_qkeras) | QKeras | The basic flow on a CNN, folded and parallel designs |
| [`residual_brevitas`](residual_brevitas) | Brevitas (PyTorch) | Depthwise-separable and residual layers, a raw PyTorch export, a throughput target |
| [`reconfigurable_mdc`](reconfigurable_mdc) | QKeras | Two networks sharing layers, merged by MDC into one reconfigurable accelerator |

The scripts need `pip install -r requirements-examples.txt` (QKeras examples) or PyTorch, torchvision and
Brevitas (Brevitas example). `verify.py` needs `g++`, `make` and the Vitis HLS headers
(`export VITIS_INCLUDE=<Vitis_HLS>/include`).
