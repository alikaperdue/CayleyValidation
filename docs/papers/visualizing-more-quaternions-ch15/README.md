# Visualizing More Quaternions, Chapter 15

Chapter 15 of Andrew J. Hanson’s *Visualizing More Quaternions* (Morgan
Kaufmann, 2024) treats 3D matching and camera pose. The supplied
transcription has SHA-256
`91f89ef4e1e155d184ebacf886ced235a123f97a69bd7640f36f8b53818f54cf`. The tests use self-contained fixtures.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch15
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch15/README.md) for the exact
environment used for the saved run, the [findings](FINDINGS.md) for
derivations and scope, and the [pytest output](results/test-output.txt)
for individual outcomes.

## Chapter coverage

| Source | Executable check |
| --- | --- |
| §§15.1–15.2, Eqs. 15.3–15.15 | Sandwich coefficients, profile signs, inconsistent adjugate constraints, and distinct singular cases. |
| §§15.3–15.4 and §15.6 | Determinant ratios, cross-product completion, and Frobenius correction on noisy data. |
| §15.5, Eqs. 15.60 and 15.69–15.70 | LHM and Z-prime residual geometry and trace-constrained fit. |
| Extension | A 7D pose outside the octonion sandwich family. |
