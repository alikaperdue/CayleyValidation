# Visualizing More Quaternions, Chapter 20

Andrew J. Hanson, *Visualizing More Quaternions* (Morgan Kaufmann, 2024),
Chapter 20, “The 4D quaternion-based coordinate and orientation frame alignment problems.” The supplied transcription has SHA-256
`ddd4cd04a176e2909d03f1e270d3ec2bcf2325d512e6b239e7f009a811861ab7`.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch20
```

See the [test guide](../../../tests/papers/visualizing_more_quaternions_ch20/README.md),
[findings](FINDINGS.md), and [saved pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §20.1, Eqs. 20.1–20.4 | Quaternion-pair action, composition, simultaneous signs, and spectrum. |
| §§20.2–20.4 | Exact and noisy pair alignment, frame alignment, and rank-one pair extraction. |
| Extension | Failure of naive composition for single octonion left products. |
