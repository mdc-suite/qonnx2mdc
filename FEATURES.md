# FEATURES TRACKER

# Features

- HARDWARE
    - [x] Precompute 1/std for BatchNorm layer (needs fix: see BatchNorm item below)
    - [ ] BatchNorm: fold to `x * scale + shift` with `scale = gamma / sqrt(var + eps)`
    - [ ] SiLU activation (`Sigmoid` + `Mul`, or one fused actor)
    - [x] Elementwise `Add` of two streams (residual connections); `Mul` still open
    - [ ] `Resize` / nearest-neighbour Upsample
    - [ ] MaxPool with stride 1 and padding
    - [x] Stream fan-out: one producer, several consumers
    - [ ] Several `Concat` layers in one network
    - [ ] Multi-output networks
    - [x] Pack more data together for higher parallelization (`--parallel`: S values per word, P outputs per cycle)
    - [ ] Consider tiling and partial array buffering
    - [ ] Support configurable bit widths (B as template parameter)

- SOFTWARE
    - [x] Conv without bias (Gemm without bias not checked)
    - [ ] Node names like `/model.0/conv/Conv` (PyTorch / Brevitas exports)
    - [x] Graph passes that rewire every consumer, not only the first one
    - [x] Add unit tests for network and partial layers
    - [x] Add golden references for HLS - Python (ONNX Runtime, QONNX executor: tests/test_example_models.py)
    - [ ] Consider at least a basic NAS to set PE and SIMD features <-- Future work
