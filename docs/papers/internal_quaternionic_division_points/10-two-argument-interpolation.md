# Two-argument interpolation and graph saturation

The toy ordinary equation $(1-t)h'=h$ gives the exact coefficients of $1/(1-t)$. The four expressions have orders $1,1,2,\infty$. With $a=s^3$, the finite orders become $3,3,6$.

For $f=ax$ and $m=2$ the raw graph equation is $a(aq-x)=0$. Saturation by $a$ gives $aq-x=0$. On the special fiber, the dimension drops from 3 for the raw graph to 2 for the saturated graph, then to 1 after imposing $q+y=0$. Truncating the last analytic relation through layers 1, 3, and 5 gives omitted orders 2, 4, and 6. The fixture uses a synthetic scalar connection and explicit elimination in a principal ideal.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_10_two_argument_interpolation
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
