# Small labeled pairs and saturation

The ambient lattice is the integral left-regular operator lattice of $(2,3)$. Evaluation at $1$ detects integrality of the coordinates. Its symmetric plane lattice has basis $i,j$, while its intersection with the order of scale $m$ has basis $mi,mj$.

The starting pair has maximum normalized trace norm $212m^2$. One nearest-integer reduction step gives $12m^2$. Enumeration over the order-basis coordinates from $-4$ to $4$ reduces it to the optimum $3m^2$. The diagonal norm $2x^2+3y^2$ also certifies the minimum beyond the box since a vector with nonzero second coordinate has norm at least 3 at scale one. Smith factors in the ambient plane lattice are $(m,m)$. Scaling one basis vector by $5$ drops the raw rank to one modulo $5$, while the saturated plane keeps dimension two. At $3$ the saturated plane also keeps dimension two, and its restricted Gram matrix has rank one.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_03_small_labeled_pairs
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
