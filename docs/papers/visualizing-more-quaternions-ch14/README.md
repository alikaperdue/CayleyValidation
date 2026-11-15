# Visualizing More Quaternions, Chapter 14

Andrew J. Hanson, “Exact 2D rotations for cloud matching and pose estimation tasks,” in *Visualizing More Quaternions*,
Morgan Kaufmann, 2024. The supplied Chapter 14 transcription has SHA-256
`9d4fdb7570f213343adc596b62aaccf47c24fe137f5c9ecdd5772a13e4d5f8b1`. The tests use self-contained fixtures.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch14
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch14/README.md) for the exact
environment used for the saved run, the [findings](FINDINGS.md) for
derivations and scope, and the [pytest output](results/test-output.txt)
for individual outcomes.

## Chapter coverage

| Source | Executable check |
| --- | --- |
| §14.1, Eqs. 14.14–14.26 | Adjugate and proper-SVD alignment, signed half-angle recovery, and a flat objective. |
| §14.2, Eqs. 14.35–14.36 | Determinant ratio, row completion, and a downhill direction in the noisy case. |
| §14.3, Eqs. 14.41–14.51 | Ray decomposition, stationary quartic, and a coefficient discrepancy in the transcription. |
| Extension | Planar rotation blocks through 64D. |
