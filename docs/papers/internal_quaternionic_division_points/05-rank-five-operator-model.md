# Rank-five operator model and polarized transport

The orthogonal-coordinate form has diagonal $(1,1,1,-1,-1)$. The anticommutator verified the pairing on 36 ordered vector pairs. The bivector $TJ^{-1}$ identifies a rank-five space, and transport there uses the exterior square divided by the similitude multiplier. The two actions agreed over $\mathbb Q$ and modulo $3,5,7$.

The simultaneous centralizer equations have rank 15 in dimension 16, leaving scalar matrices. The symplectic kernel is consequently $\{\pm I\}$. A multiplier-two diagonal map moves a chosen plane and its inverse recovers it. Composition and the formula $m(\varphi^*)^{-1}$ agreed for these synthetic polarized maps. The check concerns isogeny transport modeled on linear operators.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_05_rank_five_operator_model
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
