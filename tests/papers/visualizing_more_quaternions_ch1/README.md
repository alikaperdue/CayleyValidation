# Chapter 1 validation tests

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch1
```

| Suite | Checks |
| --- | --- |
| [test_sections.py](test_sections.py) | Hamilton table, complex planes, Rodrigues rotations, half turns, antipodal action, Pauli matrices, dual-quaternion composition, and a complexified quaternion boost. |
| [test_extensions.py](test_extensions.py) | Exact norm-composition coefficients, octonion Clifford operator relations, identity checks through 64D, zero divisors and annihilator dimensions, and sparse cancellation in dimension $2^{80}$. |

The tests use CayleyKernel's `basis`, `twist`, `cpu_multiply`, and
`conjugate` APIs. The Chapter 1 transcription is unnecessary at runtime.
The [companion](../../../docs/papers/visualizing-more-quaternions-ch1/README.md)
describes the mathematical scope and links the saved run.

## Reproduce the recorded run

The recorded run used Python 3.12, NumPy 2.4.6, pytest 9.0.3, and the Python
CPU backend from CayleyKernel revision `1344e4a95ea718171da8edf49e83e87011613adf`.

```sh
cd /home/alika/project/CayleyValidation/CayleyValidation
PYTHONPATH=/home/alika/project/CayleyKernel/CayleyKernel \
  PYTHONDONTWRITEBYTECODE=1 CAYLEY_KERNEL_CPU_BACKEND=python \
  /home/alika/patent-env/bin/python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch1
```
