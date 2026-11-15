# Visualizing More Quaternions, Chapter 10

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 10, “The 3D quaternion-based frame alignment problem.” The supplied transcription has SHA-256
`a0c65d2e6f4c528531ad45ae3b3737b3650a876eaeda7453514e859dac64f905`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch10
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch10/README.md), [findings](FINDINGS.md),
and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§10.2–10.3, Eqs. 10.9–10.36 | Relative frame products, triple traces, and lift-sign invariance. |
| §10.4 and extension | Distinct chord optima and the limits of unit frame transport through 64D. |
