# Visualizing More Quaternions, Chapter 29

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 29, “Quaternion-based embedding and visualization of the A₁ gravitational instanton.” The supplied transcription has SHA-256
`5f8889bf94dcbb441b0568ba0c6f8be3271e1cfdc6f47a987ea5eca7ca981ff8`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch29
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch29/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §29.2, Eqs. 29.1–29.4 | Maurer–Cartan signs and factor from quaternion commutators. |
| §29.3, Eqs. 29.14–29.27 | Veronese norm, interpolation coefficients, local metric and bolt fiber. |
