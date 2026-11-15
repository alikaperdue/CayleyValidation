# Visualizing More Quaternions, Chapter 18

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 18, “Quaternion averaging and the barycenter.” The supplied transcription has SHA-256
`d443587193b4989c3d777ec0d93cf699075f9de38e17653e2aa1c947718c69ad`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch18
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch18/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §18.2, Eqs. 18.1–18.9 | Relative-product scalar, chord and dropped perpendicular. |
| §18.3, Eqs. 18.11–18.20 | Frobenius mean, projective signs, geodesic contrast, and an eigenvalue tie. |
| Extension | Scalar-product and perpendicular identities through 64D. |
