# Visualizing More Quaternions, Chapter 27

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 27, “The quaternion presentation form of the discrete ADE groups.” The supplied transcription has SHA-256
`3537ad453fbd6615d53bcefa96d922b0fa858003ec7fc63300c99ee4da738aa1`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch27
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch27/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§27.2–27.6, Eqs. 27.7–27.19 | Lifted generator orders, VEF cycle and two-generator enumeration. |
