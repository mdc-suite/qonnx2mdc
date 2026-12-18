# Contributing to qonnx2mdc

Bug reports, questions and pull requests are welcome.

## Reporting a bug

Open an [issue](https://github.com/mdc-suite/qonnx2mdc/issues) with:

- the command you ran and the complete error message;
- the versions of Python, qonnx2mdc and qonnx (`pip list`);
- the QONNX model, or a small model that shows the same problem;
- for a wrong result, the output of `qonnx2mdc-verify`.

## Setting up

```bash
git clone https://github.com/mdc-suite/qonnx2mdc.git
cd qonnx2mdc
pip install -r requirements.txt    # optional: the pinned versions, for Python 3.10
pip install -e .
bash tests/run_all.sh
```

The C simulation checks need `g++`, `make` and the Vitis HLS headers
(`export VITIS_INCLUDE=<Vitis_HLS>/include`). Without the headers they print `SKIP`, as they do in the
GitHub CI: if you change a writer and cannot run them, say so in the pull request.

## Where things are

The "How it works" and "Project layout" sections of the [README](README.md) describe the flow.

| To change | Look in |
|---|---|
| a graph pass (an ONNX pattern the frontend does not handle) | `src/qonnx2mdc/transformations/`, and its place in `converter.py` |
| the generated code of a layer | `src/qonnx2mdc/writers/` |
| the cycle model or the choice of the parallelism | `src/qonnx2mdc/perf_model.py` |
| the checks on the model before any code is generated | `src/qonnx2mdc/checks.py` and `backend.py` |

## Help wanted: recent PyTorch versions

Brevitas models exported with recent PyTorch versions do not go through qonnx2mdc 1.1.0 yet. With PyTorch
2.16 and Brevitas 0.13.4:

- the QONNX export of Brevitas also needs the packages `onnxoptimizer` and `onnxscript`;
- the new exporter names nodes like `node_Conv_214`, and the backend then stops with
  `layer name 'node_Conv_214' is not of the form <Op>_<number>`: the frontend renames only the node names
  that are not valid C identifiers (`converter.py`), while the writers need the form `Conv_3`.

Support for these versions, with a test on a model exported the new way, is welcome.

## Pull requests

- Branch from `main` and keep one fix or feature per pull request.
- Add a test. Each `tests/test_*.py` runs as a plain script, and most build their own small model; start
  from the one closest to your change.
- Run `bash tests/run_all.sh`; it must end with `failed: 0`.
- Do not commit trained models or generated designs.
- Write commit messages as `fix(scope): ...`, `feat(scope): ...` or `docs(scope): ...`.

Contributions are released under the [BSD 3-Clause license](LICENSE) of the project.
