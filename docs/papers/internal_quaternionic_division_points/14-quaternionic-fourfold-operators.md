# Quaternionic fourfold operators

The eight-dimensional model is two copies of the rational division module. CayleyKernel products agree with block-matrix composition on the sampled pairs. The alternating forms $\psi\oplus\psi$ and $\psi\oplus(-\psi)$ induce the same Rosati adjoint on the diagonal action. Right multiplication by $1+i$, of reduced norm $-1$, yields an invariant Lagrangian graph for the first form. The identity yields one for the second.

Projecting alternating forms to trace-free self-adjoint operators gives ranks 5, 14, and 27 in genera two, three, and four. The genus-four operator $\operatorname{diag}(D,D^t)$ with $D=\operatorname{diag}(1,-1,0,0)$ has nonscalar square. A six-dimensional rational space cannot be a free module over the four-dimensional division algebra. These are rational module fixtures.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_14_quaternionic_fourfold_operators
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
