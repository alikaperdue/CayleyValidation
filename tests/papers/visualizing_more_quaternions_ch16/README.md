# Chapter 16 validation tests

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch16
```

The [suite](test_chapter16.py) uses CayleyKernel's Python CPU backend and
NumPy. The [companion](../../../docs/papers/visualizing-more-quaternions-ch16/README.md) maps each check to
the transcription. The transcription is unnecessary at runtime.

## Reproduce the recorded run

Python 3.12.3, NumPy 2.4.6, pytest 9.0.3, and CayleyKernel revision
`1344e4a95ea718171da8edf49e83e87011613adf`.

```sh
cd /home/alika/project/CayleyValidation/CayleyValidation
PYTHONPATH=/home/alika/project/CayleyKernel/CayleyKernel \
  PYTHONDONTWRITEBYTECODE=1 CAYLEY_KERNEL_CPU_BACKEND=python \
  /home/alika/patent-env/bin/python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch16
```
