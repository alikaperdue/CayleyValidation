# Higher-rank marking and sign controls

Enumerating two-coordinate reflection patterns gives zero, one, and six nonidentity spin-image controls fixing a rank-four span in ranks 5, 7, and 9. In the last two ranks the +1 action on the marked span coexists with a nontrivial action on the perpendicular.

At primes $3,5,7$, a bounded search in the final hyperbolic block finds primitive normals of nonzero rational norm and zero residue norm. Their saturated perpendiculars are codimension one with radical dimension one modulo the prime. Splitting these spaces takes 2, 3, and 4 two-planes in the respective ranks. Each plane retains dimension two. These are existence constructions for the selected lattices.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_13_higher_rank_sign_obstructions
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
