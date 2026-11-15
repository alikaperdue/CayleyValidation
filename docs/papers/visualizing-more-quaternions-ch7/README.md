# Visualizing More Quaternions, Chapter 7

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 7, “Introduction: 2D cloud alignment problem.” The supplied transcription has SHA-256
`b1bef0417819b68ddc8f866fd25427934f9a9348be403db9d821201322fb78a4`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch7
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch7/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §7.1, Eqs. 7.3–7.15 | Covariance, adjugate, residual, and a flat objective. |
| §7.2, Eq. 7.16 | Line matching with free twist about the aligned direction. |
