# Visualizing More Quaternions, Chapter 26

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 26, “The discrete ADE rotation groups and their quaternions.” The supplied transcription has SHA-256
`200310e64711b370642e39363cf01ec5e79eed4d159da16e569de729d44d0b6d`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch26
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch26/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§26.2, 26.4.1–26.4.5 | Signed finite group enumeration, antipodal pairs, and geometric action catalogues. |
| Eqs. 26.1, 26.12 | Pauli multiplication and pole-safe axis conjugation. |
