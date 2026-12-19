# Horizontal transport and Frobenius-paired traces

The formal ordinary-point connection is $N/(1-a)^2$ with $N^2=0$. Weight-one transport is $I+Na/(1-a)$ and induces the rank-five conjugation. The primed chart uses $b=-a$, giving a unit ratio. At $a=5$ the cross-trace tuple is $(0,0,5/4,0)$. Orders one through seven gave minimum residual valuations $2,3,4,5,6,7,8$. Wrong-chart and wrong-label controls both changed the tuple. A changed-frame calculation checked the covariance identity.

A separate semilinear fixture uses $\theta^2=2$ and $\theta^5=-\theta$ in the unramified quadratic residue extension at $5$. It checks coefficient conjugation and frame change in the intertwining identity. A geometric connection, common marked reduction, certified crystalline traces, and comparisons across Newton polygons were unavailable. The toy connection has integral coefficients and does not probe the worst factorial denominators.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_09_frobenius_paired_traces
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
