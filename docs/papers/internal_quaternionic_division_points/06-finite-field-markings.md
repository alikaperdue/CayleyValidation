# Finite-field marking incidence

The script enumerates two-planes by reduced-echelon form and partitions them into orbits of explicit symplectic transvections. Every orbit has a witness for both nondegenerate center types. Each sum has dimension four and Gram rank three.

| Field | Rank zero | Rank one square / nonsquare | Rank two determinant square / nonsquare | Total |
| --- | --- | --- | --- | --- |
| $\mathbb F_3$ | 40 | 240 / 120 | 270 / 540 | 1,210 |
| $\mathbb F_5$ | 156 | 2,340 / 1,560 | 9,750 / 6,500 | 20,306 |

An independent Witt extension starts with a matched target basis and extends it to an ambient isometry. Reflection decomposition supplies the spinor norm. Determinant and spinor correction gave ten representative-to-witness maps per field. The stabilizer rotation also changes the square class on a degenerate-plane control. The exhaustive totals apply to these two fields.

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_06_finite_field_markings
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
