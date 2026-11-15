# Visualizing More Quaternions, Chapter 3

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 3, “What are quaternions?.” The supplied transcription has SHA-256
`8a57d1b3ecfdb79decf94155348d537cdd7cb593e541deb986e84928c57a9e35`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch3
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch3/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§3.2–3.5 | Noncommuting complex pairs, Pauli matrices, and Möbius fixed points. |
| §§3.6–3.7 | Quaternion subalgebra in 8D, associativity witness, and two plane reflections. |
