# Arithmetic of the period conic

The positive $(2,3)$ plane has perpendicular diagonal form $(1,-2,-3)$. It is anisotropic over $\mathbb Q_3$: reduction forces the first two coordinates of a primitive isotropic vector to vanish, and dividing the equation by 3 forces the third. The split control has perpendicular form $(1,-1,-1)$ and a rational point.

The even Clifford products of the division perpendicular generate a four-dimensional subalgebra of the centralizer with anticommuting generator squares 2 and 3. The centralizer of the left regular action is the right action, of dimension four, so these algebras agree. The polynomial identities verify a rational parametrization of the split conic and one over $\mathbb Q(\sqrt2)$ for the division fixture. A symplectic transvection transports the split conic and commutes with the parameter swap $[s:t]\mapsto[t:s]$.

[Voight, Quaternion Algebras, Chapter 5](https://jvoight.github.io/quat-book.pdf)

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_15_arithmetic_of_the_conic
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
