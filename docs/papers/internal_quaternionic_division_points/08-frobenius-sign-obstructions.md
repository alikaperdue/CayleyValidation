# Frobenius sign obstructions

For $p=11$, $m=1$, and $\ell=5$, Hensel lifting gives $1{,}412{,}556$ as a square root of $11$ modulo $5^9$. A root exists over $\mathbb Q_5$, but the rational scalar forced by the trace argument is impossible because $v_{11}(11)=1$. The nondegenerate four-space has a one-dimensional perpendicular, so a determinant-one action fixing the span pointwise also fixes its normal line.

For the negative sign, the normal has norm $5$. Its saturated perpendicular has Gram rank four over $\mathbb Q$ and rank three on reduction, while keeping dimension four. The sign involution has minimum coefficient valuation $-1$. In the unimodular comparison lattice, the negative projector is integral and its four-dimensional form remains nondegenerate modulo $5$. These are exact operator fixtures for the contradictions.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_08_frobenius_sign_obstructions
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
