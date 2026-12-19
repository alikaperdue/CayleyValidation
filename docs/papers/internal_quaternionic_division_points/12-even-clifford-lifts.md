# Even Clifford reflection lifts

The blade product counts swaps and overlaps in the two negative generators. The 16 even blades map independently to $4\times4$ matrices and all 256 ordered products agree with that oracle. Reversion gives the product of the two vector norms. Conjugation by the lift reproduces the composition of reflections.

The rational fixture normalizes to a symplectic map. Nonsquare controls at $3,5,7$ acquire square norm after multiplication by a stabilizer lift of the same nonsquare class. Their normalized matrices preserve the symplectic form. The driver prints coefficient and matrix timings for 25 elementary lifts. This experiment uses an explicit Clifford product and matrix arithmetic because the Clifford blade signs determine the lift.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_12_even_clifford_lifts
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
