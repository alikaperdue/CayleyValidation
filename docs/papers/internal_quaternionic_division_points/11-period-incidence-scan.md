# Period incidence scan

The scan takes Plücker minors of the columns of $(\Omega;I)$ for $\Omega=\operatorname{diag}(i,it)$ and converts to primitive operator coordinates. It verifies isotropy and tests unordered pairs of signed vectors in the box $[-1,1]^5$, requiring positive Gram determinant. The small Gaussian values are exactly representable in this computation.

The pair counts at $t=1,2,3,4$ were $312,0,0,0$, giving one distinct curve argument with hits. Counts retain different signed representatives. A rank-one degenerate plane yields a rank-two complementary ternary form, giving a singular conic. This diagonal chart is a split control. A certified Hodge-generic moduli-curve intersection and geometric endomorphism classification remain outside this run.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_11_period_incidence_scan
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
