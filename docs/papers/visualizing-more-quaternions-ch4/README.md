# Visualizing More Quaternions, Chapter 4

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 4, “What is quaternion visualization?.” The supplied transcription has SHA-256
`d1a94532cb197ccd096966e707e233d4e424e907d427a772392efb65245ff7e9`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch4
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch4/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§4.1–4.3, Eqs. 4.1–4.5 | Projection distortion, equator, and an overlapping coordinate chart. |
| Extension | Meridian metric for coordinate spheres through ambient dimension 32. |
