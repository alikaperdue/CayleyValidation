# Visualizing More Quaternions, Chapter 16

Andrew J. Hanson, “Quaternion protein frame maps,” in *Visualizing More Quaternions*,
Morgan Kaufmann, 2024. The supplied Chapter 16 transcription has SHA-256
`e427f1e29d68d50c805ed36e2938d5069b960d2b0b6e60fa6380dc4051f0853c`. The tests use self-contained fixtures.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch16
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch16/README.md) for the exact
environment used for the saved run, the [findings](FINDINGS.md) for
derivations and scope, and the [pytest output](results/test-output.txt)
for individual outcomes.

## Chapter coverage

| Source | Executable check |
| --- | --- |
| §§16.3–16.4 and §16.7 | Kernel-relative angles, SLERP, and continuous lifts of signed frame sequences. |
| §16.5, Eqs. 16.4–16.5 | Synthetic C-alpha and peptide frames, rigid-motion equivariance, and a collapsed projection collision. |
| §16.6, Eqs. 16.6–16.11 | Circular helix frames, total turning, and idealized beta-sheet alternation. |
| §16.9.3 and extension | Quaternion axial rings and left-product orbits in 8D through 64D. |
