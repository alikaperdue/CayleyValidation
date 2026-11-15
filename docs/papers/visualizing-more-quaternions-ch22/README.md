# Visualizing More Quaternions, Chapter 22

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 22, “Quantum computing and quaternion qubits.” The supplied transcription has SHA-256
`09d0e5a63ded3edd75ae4a05839b22077146fb767431171ecd818adc5ff7659d`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch22
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch22/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§22.2–22.4, Eqs. 22.8–22.14 | Bloch phase fibers, signed Pauli convention, and composed gate lifts. |
| §22.5, Eqs. 22.15–22.24 | Density embeddings and overlaps for one through three qubits. |
