# Chapter 25 validation tests

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch25
```

The [test module](test_chapter25.py) uses NumPy, pytest, and CayleyKernel.
The [companion](../../../docs/papers/visualizing-more-quaternions-ch25/README.md) lists the
chapter equations it checks. The fixtures are self-contained.

## Reproduce the recorded run

Python 3.12.3, NumPy 2.4.6, pytest 9.0.3, and CayleyKernel revision
`1344e4a95ea718171da8edf49e83e87011613adf`.

```sh
cd /home/alika/project/CayleyValidation/CayleyValidation
PYTHONPATH=/home/alika/project/CayleyKernel/CayleyKernel \
  PYTHONDONTWRITEBYTECODE=1 CAYLEY_KERNEL_CPU_BACKEND=python \
  /home/alika/patent-env/bin/python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch25
```
