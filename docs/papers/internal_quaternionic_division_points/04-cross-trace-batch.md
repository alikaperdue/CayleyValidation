# Batched cross-traces

Two common-symbol fixtures use identity transport. Their row-major cross-trace tuples were $(0,10,18,-16)$ and $(0,6000000,1000000,1000004)$. The second fixture has large cancelling terms. The bounded masked path and the independent exact matrix oracle gave identical traces. A conservative intermediate bound was $72{,}000{,}072{,}000{,}000$, below $2^{53}$ for the CPU replay. The complex-radical replay used four real CPU calls per complex product and agreed on every coefficient within absolute tolerance $0.02$. The matrix oracle certifies exact zeros. A separate general-operator fixture checks the four cross-traces after nonidentity transvection transport.

Set CAYLEY_QM_GPU_REPEATS to a positive integer to enable the optional device comparison. It compares the two encodings with batched matrix products and prints synchronized stage timings. CuPy and a working GPU driver were unavailable on this host. The recorded results cover CPU execution.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_04_cross_trace_batch
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
