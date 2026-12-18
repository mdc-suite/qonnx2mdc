# qonnx2mdc

[![tests](https://github.com/mdc-suite/qonnx2mdc/actions/workflows/tests.yml/badge.svg)](https://github.com/mdc-suite/qonnx2mdc/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/qonnx2mdc.svg)](https://pypi.org/project/qonnx2mdc/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/mdc-suite/qonnx2mdc/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25388381.svg)](https://doi.org/10.5281/zenodo.25388381)

**From a quantized neural network to a dataflow FPGA accelerator, and to reconfigurable accelerators that run
several networks on one datapath.**

qonnx2mdc reads a quantized CNN in [QONNX](https://github.com/fastmachinelearning/qonnx) format (from QKeras,
Brevitas or any QONNX exporter) and generates a streaming dataflow accelerator: one Vitis HLS C++ actor per
layer stage, the dataflow network that connects them, synthesis scripts, and a C++ testbench of the whole
network. The same network is written for [MDC](https://mdc-suite.github.io/), which merges several networks
into one reconfigurable datapath that shares the actors they have in common.

## Features

- **Reconfigurable multi-network accelerators.** Every design is also written as CAL actors and an XDF
  network for MDC, which merges several networks (different precisions, different tasks) into one datapath
  and instantiates their common actors once.
- **Throughput-driven sizing.** A cycle model of every generated actor picks, layer by layer, how many
  channels each stream word carries and how many outputs each processing element computes per cycle, to
  reach `--target-fps` with the fewest multipliers. Two products share one DSP where the operand widths
  allow it.
- **Exact fixed-point arithmetic.** Every type is derived from the QONNX quantizers (power-of-two scales map
  onto `ap_fixed`); accumulators and residual sums are sized so they never round or overflow.
- **Verification built in.** `qonnx2mdc-verify` runs the generated whole-network testbench and the QONNX executor on
  the same inputs and reports the difference, the top-1 accuracy of both, and any word left on the streams.
- **Mobile CNN layers.** Standard, grouped and depthwise convolutions, residual additions, concatenation,
  pooling, batch normalization and dense layers.

## How it works

```mermaid
flowchart LR
    A["QONNX model<br/>(QKeras, Brevitas)"] --> B["frontend<br/>graph passes"]
    B --> C["backend<br/>fixed-point types,<br/>parallelism, writers"]
    C --> D["Vitis HLS C++ actors<br/>+ TCL scripts"]
    C --> E["CAL actors<br/>+ XDF network"]
    C --> F["whole-network<br/>C++ testbench"]
    E --> G["MDC<br/>reconfigurable datapath"]
    D --> H["Vitis HLS / Vivado"]
    F --> I["qonnx2mdc-verify<br/>against QONNX"]
```

1. The **frontend** (`frontend.py`, `transformations/`) cleans the graph: it removes reshapes,
   transposes, flattens and identities (reordering dense weights where a flatten changes the order), folds
   quantized weights and biases, turns integer quantization into fixed point and MatMul into Gemm. The result
   is saved as `new_qonnx_model.onnx`.
2. The **backend** (`backend.py`, `writers/`) infers the fixed-point type of every tensor
   (`json.json`), chooses the parallelism of every layer (`perf_report.txt`), and writes the actors, the
   network and the scripts.

### Supported layers

| ONNX op | Notes |
|---|---|
| `Conv` | any kernel and stride, symmetric padding, no dilation; grouped and depthwise |
| `Gemm`, `MatMul` | dense layers, after a flatten or a global pooling |
| `Relu`, `Sigmoid` | |
| `BatchNormalization` | |
| `MaxPool` | without padding |
| `GlobalAveragePool`, `ReduceMean` over H and W | |
| `Add` | residual connections |
| `Concat` | along the channels |
| `Quant` | sets the fixed-point type of the layer before it |

A model with any other operator is refused with an error that names it.

## Installation

Python 3.10 or newer on Linux (tested on 3.10 and 3.12).

```bash
pip install qonnx2mdc
```

This installs two commands, `qonnx2mdc` and `qonnx2mdc-verify`. For development, from a clone:

```bash
git clone https://github.com/mdc-suite/qonnx2mdc.git
cd qonnx2mdc
pip install -e .
```

To synthesize the actors you need [Vitis HLS](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vitis/vitis-hls.html);
to simulate the whole network, `g++`, `make` and the Vitis HLS headers; to build reconfigurable accelerators,
[MDC](https://mdc-suite.github.io/).

With Docker (the image also holds the packages of the examples):

```bash
docker build -t qonnx2mdc .
docker run -it --rm -v "$PWD":/work -w /work qonnx2mdc bash
```

## Quick start

```bash
qonnx2mdc model.onnx out                                    # generate
export VITIS_INCLUDE=<Vitis_HLS>/include
qonnx2mdc-verify model.onnx out --images 16                 # check against QONNX
cd out/example_output/Cpp && vitis_hls -f TCL_file.tcl      # synthesize every actor
```

Options of `qonnx2mdc`:

| Option | Meaning |
|---|---|
| `--parallel` | Generate the parallel design: several channels per stream word, several outputs per cycle. |
| `--target-fps N` | Images per second the design must reach; sets the parallelism of every layer. |
| `--clock-mhz F` | Clock of the HLS scripts and of the performance report (default 100). |
| `--part P` | FPGA part of the HLS scripts (default `xck26-sfvc784-2LV-c`; for example `xczu9eg-ffvb1156-2-e`). |

Output:

```
out/
├── new_qonnx_model.onnx    # the model after the frontend
└── example_output/
    ├── json.json           # fixed-point type of every layer
    ├── perf_report.txt     # cycles per image, MACs and multipliers of every actor
    ├── CAL/                # CAL actors and XDF_file.xdf, the input of MDC
    ├── Cpp/                # one folder per layer, TCL_file.tcl, Testbench_vitis_hls.cpp, Makefile
    └── HLS/fifo_gen.v      # FIFO that connects the actors
```

`qonnx2mdc-verify MODEL OUT` builds `Cpp/Testbench_vitis_hls.cpp` (the actors wired as in the XDF, raw bits between
them as in the FIFOs), runs random inputs or `--inputs x.npy [--labels y.npy]`, and exits with an error if a
word is left on a stream or the difference from QONNX is above `--tolerance` (a fraction of the output range,
default 2 %).

## Examples

[`examples/`](https://github.com/mdc-suite/qonnx2mdc/tree/main/examples) trains small networks with QKeras and Brevitas, generates them and verifies them:
a CNN, a depthwise-separable residual network, and two networks merged into one reconfigurable accelerator.
To start, the notebook [`examples/mnist_qkeras/tutorial.ipynb`](https://github.com/mdc-suite/qonnx2mdc/blob/main/examples/mnist_qkeras/tutorial.ipynb)
goes through the whole flow step by step.

## Contributing

Bug reports, questions and pull requests are welcome: see
[CONTRIBUTING.md](https://github.com/mdc-suite/qonnx2mdc/blob/main/CONTRIBUTING.md). For questions and ideas,
use [Discussions](https://github.com/mdc-suite/qonnx2mdc/discussions).

## Tests

```bash
export VITIS_INCLUDE=<Vitis_HLS>/include    # optional: without it the C simulation checks are skipped
bash tests/run_all.sh
```

Every generator feature has a test that builds a small model, generates it, and compiles and simulates the
C++ against the QONNX executor or against the other design style. `tests/test_example_models.py` does the
same for every model in the folder `QONNX2MDC_MODELS`.

## Project layout

```
src/qonnx2mdc/
├── cli.py              # the qonnx2mdc command
├── verify.py           # the qonnx2mdc-verify command: generated design against the QONNX model
├── frontend.py         # load and transform the model
├── converter.py        # order of the graph passes
├── checks.py           # model checks before the backend
├── backend.py          # types, parallelism, writers
├── perf_model.py       # cycles per actor, parallelism chooser
├── transformations/    # QONNX graph passes
├── templates/          # C++ headers copied into the output
└── writers/            # HLS and CAL writers per layer, XDF, TCL, testbench
tests/                  # bash tests/run_all.sh
examples/               # trained examples with QKeras and Brevitas
```

## Publications

- F. Manca, F. Ratto, C. Rubattu, L. Raffo and F. Palumbo, "Adaptive CNN Acceleration on FPGAs: Closing the Gap
  With State-of-the-Art Solutions," *IEEE Embedded Systems Letters*, vol. 18, no. 4, pp. 257-261, Aug. 2026.
  [doi:10.1109/LES.2025.3599237](https://doi.org/10.1109/LES.2025.3599237)
- F. Manca, R. Testa, F. Ratto, M. Yaacoub, M. Valle, L. Raffo and F. Palumbo, "Runtime Reconfigurable FPGA
  Accelerator for Tactile Texture Classification Based Shallow CNN," *2025 20th International Conference on PhD
  Research in Microelectronics and Electronics (PRIME)*, Taormina, Italy, 2025, pp. 1-4.
  [doi:10.1109/PRIME66228.2025.11203750](https://doi.org/10.1109/PRIME66228.2025.11203750)
- F. Manca, F. Ratto and F. Palumbo, "ONNX-to-Hardware Design Flow for Adaptive Neural-Network Inference on
  FPGAs," *Embedded Computer Systems: Architectures, Modeling, and Simulation (SAMOS 2024)*, LNCS, Springer,
  2025, pp. 85-96. [doi:10.1007/978-3-031-78380-7_7](https://doi.org/10.1007/978-3-031-78380-7_7)

## Acknowledgements

Funded by the European Union, by grant No. 101135183. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.

## License

BSD 3-Clause. See [LICENSE](https://github.com/mdc-suite/qonnx2mdc/blob/main/LICENSE).

## Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{manca2025onnx,
  author    = {Federico Manca and Francesco Ratto and Francesca Palumbo},
  title     = {ONNX-to-Hardware Design Flow for Adaptive Neural-Network Inference on FPGAs},
  booktitle = {Embedded Computer Systems: Architectures, Modeling, and Simulation -- Proceedings of the 24th International Conference, SAMOS 2024, Part II},
  pages     = {85--96},
  year      = {2025},
  publisher = {Springer},
  address   = {Berlin, Heidelberg},
  doi       = {10.1007/978-3-031-78380-7_7},
  url       = {https://doi.org/10.1007/978-3-031-78380-7_7},
  keywords  = {Convolutional Neural Networks, Approximate Computing, FPGAs, Cyber-Physical Systems},
  location  = {Samos, Greece}
}
```
