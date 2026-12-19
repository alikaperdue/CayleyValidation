# Quaternionic division points on curves in the Siegel threefold

[Preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) · [Experiment prompts](EXPERIMENT_PROMPTS.md)

Run all 17 experiments from the CayleyValidation root with CayleyKernel and NumPy available.

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest discover \
  -s tests/papers/internal_quaternionic_division_points -t . -v
```

For a source checkout, set PYTHONPATH to the CayleyKernel checkout. NumPy is required for experiment 4. All other experiments use the Python standard library and, where called, the CayleyKernel basis API.

## Verified run

All 17 focused tests passed with Python 3.14.3 and the CayleyKernel Python CPU backend at kernel revision 1344e4a95ea718171da8edf49e83e87011613adf. Reports 4, 9, 11, 16, and 17 record the device or geometric comparisons still outside the verified run.

## Findings

The 17 numbered reports below are this collection's findings documents.
`EXPERIMENT_PROMPTS.md` contains the original experiment specifications,
not a findings summary. Results and limitations are recorded in the reports;
there is currently no separate set of curated output files requiring a
`results/` directory.

1. [Recover the quaternion algebra from a Rosati pair](01-recover-quaternion.md)
2. [Discriminants, orders, and the split control](02-discriminants-and-orders.md)
3. [Small labeled pairs and saturation](03-small-labeled-pairs.md)
4. [Batched cross-traces](04-cross-trace-batch.md)
5. [Rank-five operator model and polarized transport](05-rank-five-operator-model.md)
6. [Finite-field marking incidence](06-finite-field-markings.md)
7. [Which equations force a common sign](07-off-diagonal-signs.md)
8. [Frobenius sign obstructions](08-frobenius-sign-obstructions.md)
9. [Horizontal transport and Frobenius-paired traces](09-frobenius-paired-traces.md)
10. [Two-argument interpolation and graph saturation](10-two-argument-interpolation.md)
11. [Period incidence scan](11-period-incidence-scan.md)
12. [Even Clifford reflection lifts](12-even-clifford-lifts.md)
13. [Higher-rank marking and sign controls](13-higher-rank-sign-obstructions.md)
14. [Quaternionic fourfold operators](14-quaternionic-fourfold-operators.md)
15. [Arithmetic of the period conic](15-arithmetic-of-the-conic.md)
16. [Branch-loop monodromy of a genus-two family](16-genus-two-monodromy.md)
17. [Rosati adjointness on marked torsion](17-torsion-rosati-pairing.md)
