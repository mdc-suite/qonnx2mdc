# QONNX2MDC

Python tool that turns a quantized [QONNX](https://github.com/fastmachinelearning/qonnx) model into the sources needed to build a CNN accelerator on FPGA.

It generates:

- **HLS C++** actors, one per layer, for [Vitis HLS](https://www.xilinx.com/products/design-tools/vitis/vitis-hls.html).
- **CAL** actors and an **XDF** dataflow network for the [MDC](https://mdc-suite.github.io/) tool. MDC can merge several networks into one reconfigurable datapath.
- A Vitis HLS **TCL** script and a C++ **testbench** of the whole network, wired from the XDF
  (`make -C Cpp -j8 HLS_INCLUDE=<Vitis_HLS>/include`, then `Cpp/build/testbench input.txt IMAGES VALUES_PER_IMAGE`).
- A Verilog FIFO (`fifo_gen.v`) for connecting the generated actors.

## How it works

```
QONNX model ──> frontend ──> backend ──> CAL/ + Cpp/ + HLS/ + TCL + XDF + testbench
               (src/frontend.py,   (src/backend.py,
                src/converter.py)   src/writers/)
```

1. **Frontend** loads the model and runs graph transformations (`src/transformations/`): removes Squeeze, Reshape, Transpose, Identity and Flatten nodes, turns a ReduceMean over H and W into GlobalAveragePool, folds Add into Conv, folds quantized weights, converts integer quantization to fixed point, turns MatMul into Gemm, and forces 4D shapes. The cleaned model is saved as `new_qonnx_model.onnx` in the output folder.
2. **Backend** infers the fixed-point precision of each layer (`json.json`) and calls one writer per node (`src/writers/`).

### Supported layers

| ONNX op | Writer |
|---|---|
| `Conv` (also grouped and depthwise) | `ConvWriter` |
| `Gemm` (and `MatMul`, converted) | `GemmWriter` |
| `Relu` | `ReluWriter` |
| `BatchNormalization` | `BatchNormalizationWriter` |
| `MaxPool` | `MaxPoolWriter` |
| `GlobalAveragePool` | `GlobalAveragePoolWriter` |
| `Sigmoid` | `SigmoidWriter` |
| `Concat` | `ConcatWriter` |
| `Add` (residual connections) | `AddWriter` |

`Quant` nodes set layer precision and are not turned into actors. A model with any other op is refused with an error naming the op.

### Tested models

- Classic CNNs for MNIST (Conv, MaxPool, BatchNormalization, Relu, Gemm, Sigmoid), exported from QKeras and Brevitas.
- MobileNetV2 (depthwise-separable residual network with Add, GlobalAveragePool and a Gemm classifier), for MNIST (C simulation) and for ImageNet at 224x224 with 4-bit weights and 8-bit activations, generated with `--parallel`: bit exact between the C testbench and the RTL simulation, and run on a ZCU102 board.

## Installation

Tested with Python 3.10.10 on Linux. For a Docker setup, see [README_Docker.md](README_Docker.md).

```bash
git clone https://github.com/mdc-suite/qonnx2mdc.git
cd qonnx2mdc

conda create -n qonnx2mdc python=3.10.10
conda activate qonnx2mdc
pip install -r requirements.txt
```

`requirements.txt` holds what the tool and its tests need. The notebooks in `examples/` also need `pip install -r requirements-examples.txt` (TensorFlow, QKeras, Jupyter).

Optional tools:

- **Vitis HLS**: synthesize and simulate the generated C++.
- **MDC**: build the reconfigurable dataflow from the CAL/XDF output.

No conda? Get Miniconda from <https://docs.anaconda.com/free/miniconda/>.

## Usage

Run the script from `src/`, because it uses local imports:

```bash
cd src
python qonnx2mdc.py /path/to/model.onnx /path/to/output_dir
```

Output tree:

```
/path/to/output_dir/example_output[_<timestamp>]/
├── json.json           # per-layer fixed-point precision
├── perf_report.txt     # cycles per image of every actor (see "Performance report")
├── CAL/                # CAL actors + XDF_file.xdf
├── Cpp/                # one folder per layer, my_types.h, my_sizes.h,
│                       # Testbench_vitis_hls.cpp (+ tb_<layer>.cpp per layer folder),
│                       # Makefile, TCL_file.tcl
└── HLS/fifo_gen.v
```

If `example_output` already exists, a new folder with a timestamp suffix is created.

Options:

| Option | Meaning |
|---|---|
| `--parallel` | Generate the parallel design (see below) instead of one value per stream word. |
| `--target-fps N` | Images per second the design must reach; sets the parallelism of every layer. |
| `--clock-mhz F` | Clock of the HLS scripts and of the performance report (default 100). |
| `--part P` | FPGA part of the HLS scripts (default `xck26-sfvc784-2LV-c`, e.g. `xczu9eg-ffvb1156-2-e` for a ZCU102). |

Example, a design for 2000 images/s at 250 MHz on a ZCU102:

```bash
python qonnx2mdc.py model.onnx out --parallel --target-fps 2000 --clock-mhz 250 --part xczu9eg-ffvb1156-2-e
```

### Performance report

The generated network is a dataflow pipeline: it processes one image every `period` cycles, where
`period` is the number of cycles per image of its slowest actor. `perf_report.txt` lists every actor
with its cycles per image, its multiply-accumulates (MACs) per image, its lanes (output channels
computed in parallel) and its multipliers, slowest first, and ends with the throughput at the clock
of the generated TCL script (`--clock-mhz`, default 100) and the total multipliers. When a pe has at most 64 window reads
and 64 outputs per pixel, Vitis HLS unrolls the whole window, so it builds window x lanes
multipliers; the report counts them. The
counts come from the loop trip counts of the generated code (`src/perf_model.py`), checked against
Vitis HLS csynth reports and Verilog co-simulations.

The report has three tables:

- **fully unrolled pes**: the generated code. Every Conv pe computes all `Co/group` outputs of an
  input value in parallel, and the Gemm all its outputs.
- **folded pes**: for each Conv and Gemm pe, the lanes (a divisor of `Co/group`) with the fewest
  multipliers that keep it within the period. Only a report for now: the generated pes are not
  folded yet.
- **parallel design**: the design written with `--parallel`. Every stream word carries S channels of one
  pixel (column `S`), the line buffer sends a whole K x K x S window per cycle and replays it `Co/P`
  times, and each Conv or Gemm pe computes P output channels per cycle (column `lanes`; a depthwise
  Conv uses P = S). For each node the chooser picks the (S, P) with the fewest products that keeps it
  within the period, and adds a width converter actor (`convert_...`) where a producer and its
  consumer use words of different widths. Two products share one DSP where the weight and activation widths allow it (8-bit weights included).

The period defaults to the slowest actor with every pe unrolled, so folding keeps the throughput.
To fold further, give a lower target throughput:

```bash
python qonnx2mdc.py /path/to/model.onnx /path/to/output_dir --target-fps 100
```

`--clock-mhz 200` sets the clock of the Vitis HLS scripts (a 5 ns period) and of the report.

### Synthesize with Vitis HLS

```bash
cd /path/to/output_dir/example_output/Cpp
vitis_hls -f TCL_file.tcl
```

On Windows, run the same command from the Vitis HLS command prompt.

## Tutorial: MNIST

1. Open the notebook `examples/mnist_tutorial_mdc .ipynb` (the file name has a space before `.ipynb`). It trains a small CNN with QKeras and exports it to QONNX.
   ```bash
   cd examples
   jupyter notebook
   ```
2. Convert the exported model:
   ```bash
   cd ../src
   python qonnx2mdc.py ../examples/<exported_model>.onnx ../qonnx2mdc_outputs
   ```
3. Optional: synthesize with Vitis HLS (see above).

More notebooks in `examples/`:

- `reconfigurable_mnist_tutoirial.ipynb`: exports two MNIST models to merge in one reconfigurable MDC build.
- `inception_net.ipynb`: Inception-style network with `Concat`.
- `IEEE_ESL/IEEE_ESL_example.ipynb`: how the models in the IEEE ESL paper were obtained (A8-W8, Mixed-2).

## Tests

```bash
bash tests/run_all.sh
```

runs every `tests/test_*.py` and prints `pass`, `FAIL` or the number of skipped checks for each file. The C simulation tests need `g++`, `make` and the Vitis HLS headers: set `VITIS_INCLUDE=<Vitis_HLS>/include`, or source Vitis' `settings64.sh`; without them those checks are skipped. `tests/test_example_models.py` generates every model in the folder `QONNX2MDC_MODELS` (default `Mnist_Training/`) in both designs, runs the generated testbench and compares the output with the QONNX executor.

## Roadmap

Planned layers and fixes are tracked in [FEATURES.md](FEATURES.md).

## Project layout

```
src/
├── qonnx2mdc.py        # CLI entry point
├── frontend.py         # load + transform model
├── converter.py        # transformation pipeline
├── backend.py          # precision inference + writer dispatch
├── perf_model.py       # cycles per actor, slowest actor, (S, P) chooser
├── checks.py           # model checks before the backend
├── transformations/    # QONNX graph passes
├── templates/          # C++ headers copied into the output
└── writers/            # per-layer HLS/CAL writers, XDF, TCL, testbench
tests/                  # tests (bash tests/run_all.sh)
examples/               # tutorials and notebooks
```

## Acknowledgements

Funded by the European Union, by grant No. 101135183. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.

## License

BSD 3-Clause. See [LICENSE](LICENSE).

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
