# Visualizing More Quaternions, Chapter 25

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 25, “Geometry of the ADE symmetries of the 2-sphere.” The supplied transcription has SHA-256
`d4c771bbc9518905e5f41d5f4f1ffc8a4ddd4259c0a1ab6553fe1f293abede9e`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch25
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch25/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§25.2–25.3 | Cyclic digon orbits and dihedral bipyramid incidence and symmetry. |
| §§25.4–25.6, including Eq. 25.15 | Platonic geometry, normalized centers, and quaternion actions. |
