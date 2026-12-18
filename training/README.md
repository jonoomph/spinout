# Training

Everything for training a driving model in Spinout lives in this folder, with its own packages. The simulator does not need any of it: `pip install -r requirements.txt` in the folder above stays six packages.

The plan is in [docs/training-plan.md](../docs/training-plan.md).

## Install

Training has its own environment, which also holds the simulator's packages, so one process can drive and train. It needs Python 3.10 or newer and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 training/.venv
uv pip install --python training/.venv/bin/python -r training/requirements.txt
```

Run everything from the top of the repository, as `training/.venv/bin/python -m training.<script>`.

## Rules

- Code here may import `src`. Nothing in `src/`, `tools/` or `tests/` may import this folder, torch, lightning or onnx: `tests/test_dependencies.py` checks it.
- A trained model reaches the simulator as an ONNX file, never as Python code.
- Use the well-known packages as they are meant to be used: Lightning for the training loop, torchvision for the vision part. No hand-written training loops, optimizers or model zoos.
- Tests for this folder go in `training/tests/`, and run only in this environment.
