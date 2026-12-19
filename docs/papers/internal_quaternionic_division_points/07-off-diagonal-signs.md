# Which equations force a common sign

The script generates 25 rank-five spin-image operators linearly independent modulo 101. This certifies a spanning set of rational endomorphisms. Opposite label signs survived both diagonal trace entries and failed both off-diagonal entries. A common sign survived all four.

After the signs are parameterized, each retained equation is an edge of a bipartite graph. Any three of the four edges connect all four labels, and no two do. The paper uses the full matrix to obtain factorization and sign coupling. The zero-factor control hides one label and the isotropic control admits reciprocal rescaling without changing its norm.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_07_off_diagonal_signs
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
