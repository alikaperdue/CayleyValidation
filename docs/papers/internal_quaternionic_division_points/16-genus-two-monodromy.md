# Branch-loop monodromy of a genus-two family

Take $y^2=(x-t)\prod_{j=1}^5(x-j)$ and $t_0=i$. Star arcs to the five fixed branch points have disjoint interiors. Their lifts meet once over the common branch point. The local map $z\mapsto z^2$ lets the angular ordering orient the lifted cycles with pairing $+1$ above the diagonal. The first four lifts form an integral basis because their intersection determinant is one. Pairing with them determines the fifth as $(-1,1,-1,1)$.

Pushing $t$ once around a fixed branch point gives a full twist along the arc. Its lift acts by a square of a Dehn twist. The script uses one orientation convention; inversion preserves the connected Lie closure. The logarithms of the five transvections generate a 10-dimensional Lie algebra, the full $\mathfrak{sp}_4$. Powers of each unipotent element are Zariski dense in its one-parameter subgroup, which gives a connected-monodromy certificate and the associated Hodge-genericity criterion.

The induced rank-five action has quadratic evaluation rank 14 of 15 on an exact synthetic isotropic seed, leaving the quadric relation through degree two. Period integrals and numerical continuation were outside this run.

[Birman–Hilden correspondence for lifts of half twists](https://proceedings.centre-mersenne.org/item/10.5802/wbln.23.pdf)

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_16_genus_two_monodromy
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
