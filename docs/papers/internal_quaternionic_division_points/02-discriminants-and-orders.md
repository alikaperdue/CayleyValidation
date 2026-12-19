# Discriminants, orders, and the split control

The local Hilbert-symbol sweep returned finite ramification sets empty, $\{2,3\}$, $\{2,5\}$, $\{3,5\}$, and empty for $(1,1)$, $(2,3)$, $(2,5)$, $(3,5)$, and $(2,7)$, respectively. All symbols split at the real place since both parameters are positive. The reduced discriminants were 1, 6, 10, 15, and 1.

The orders $1,mi,mj,mij$ were closed and adjoint-stable for $m=1,3,5$. Their symmetric bases have ambient index $m^2$. The orthogonal mixed pair $m(i+j),m(-bi+aj)$ recovers the same local invariants and has index $m^2(a+b)$. All 240 order-basis products agreed with exact regular matrices. In the split control, the transpose-fixed trace-free plane is positive and $(1+i)(1-i)=0$ is an explicit zero-divisor product. The fixtures classify rational algebras and orders.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_02_discriminants_and_orders
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
