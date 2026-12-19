# Experiment guide

Status: baseline reports reviewed; see [evidence](results/reviewed-baseline1/README.md). [Summary](1707.07318v4.md),
[commands](REPRODUCE.md), [findings](FINDINGS.md).

| Case in report | Printed source | Measurement and interpretation |
| --- | --- | --- |
| `candidate-elimination` | Sections 4,7-8, Tables 7.1,8.1, pp.3-9 | Enumerate 32 laws; record surviving initial-point and complete finite cyclic-sign sets. Compare counts 16 and the eight listed laws; this does not test the kernel or prove completeness outside this candidate class. |
| `transpose-*` | Sections 9,14 | Compare signs of transposed law with reversed arguments on every pair below cutoff. |
| `successors-*` | (9.4)-(9.7), p.10 | Enumerate positive lower triples and every printed successor. |
| `fano-*` | Section 10, pp.10-11 | Check the seven printed oriented triples for each law. No graphics/pixel comparison. |
| `section13-*` | Section 13, pp.16-17 | Independently transcribed four parity cells against generic candidate recursion; every r,s below cutoff/2. |
| `table14-*` | Table 14.1, p.18 | Literal C,L,T,D,N blocks times lower twist; actual diagonal uses -D. For transposes L/T switch places under matrix transposition. |
| `12.13-printed`, `12.14-printed` | p.15 | Literal scalar formulas against the corresponding displayed product, using P3 as an applicable instance. Count disagreements and retain up to eight witnesses. Disagreement is a scientific result, not a harness failure. |
| `12.13-repair`, `12.14-repair` | Proposed corrections, summary | Separate regressions for r-based conjugation and reversed factors. A pass supports the correction, never the printed assertion. |
| `tree`, `tree-example` | Table 16.1, p.21 | Independently coded MSB-first finite-state tree against the P2 recursion; printed (93,37) example included even with a smaller cutoff. |
| `ratio-16.1`, `ratio-open-interior` | (16.1), p.21 | All positive p,q below cutoff satisfying exact integer inequalities; first case includes the printed diagonal endpoint, second removes it as a separate restriction. No floating ratio boundaries. |
| `16.2`, `16.3`, `16.4` | p.21 | Exhaust every 0<=r,s<2^n for every 0<=n<m<=max-bit. The bound is on index bits, not a dense allocation. |
| `dense-law` | Eight products, pp.8,16-17 | Kernel-backed recursive dense products versus exact bounded-integer contraction of the generic sign model, all eight laws at selected dimensions. This verifies the paper adapter, not CayleyKernel. |
| `floating-law` | Same products; numerical extension | Unit-scale Gaussian vectors, rounded once to requested precision; compare with FP64 host sign contraction of the same rounded operands. Record maximum absolute error and tolerance. |
| `moufang` | Section 11, p.13 | Evaluate `(x y)(z x) - x((y z)x)` on seeded bounded-integer vectors. Dimension eight has four octonion positive controls; other dimensions are extensions. Preserve a largest-residual witness with full operands and residual. |
| `zero-divisor-family` | Section 11, p.13 | Every distinct positive p,q below half the dimension: `(e_(2p)+e_(2q+1))(e_(2p+1)+e_(2q))`. P1/P2 and transposes carry the printed zero-product assertion; P0/P3 and transposes are negative controls. Retain a nonzero-product witness when present. |

## Execution, controls and precision

CPU mode uses NumPy and CayleyKernel `cpu_multiply`, which computes FP64.
It needs neither a GPU nor a compiled GPU library. GPU mode requires CuPy,
a CUDA device and a loaded compiled CayleyKernel; prerequisites fail the run
without a CPU fallback. No GPU experiments were run during preparation.

The recursive product implements the paper's eight laws directly above
quaternion leaves. All eight have the same quaternion table up to transpose.
Leaves convert shuffle coordinates to the kernel's block coordinates by
bit reversal; untransposed laws reverse operands. This uses trusted kernel
products rather than reimplementing them. GPU leaves call `multiply` on
CuPy arrays. Conjugation, shuffling, additions and subtraction remain on the
device; the paper recursion is scheduled by host Python. These are small
kernel leaves, not a performance benchmark of full-dimension multiplication.

GPU host work: exact sign/classification/tree/family scans, seeded input
generation, FP64 reference contractions, transfers of finished dense results,
residual aggregation and JSON serialization. The exact cases in a GPU report
are host computations, not independent GPU evidence for the sign tree.

Integer sign checks have zero tolerance. Dense integer and Gaussian controls
use absolute tolerance `dimension * 2e-12` (FP64) or `dimension * 2e-5`
(FP32). Integer control operands are in [-2,2]. Gaussian vectors are scaled
by `1/sqrt(dimension)`. These bounds are practical checks, not rigorous
roundoff estimates; inspect actual residuals. CPU FP32 is rejected because
the kernel CPU API computes FP64. Moufang observations use the same absolute
threshold and cannot resolve smaller defects. Every dense dimension is a
finite algebra; no continuum mesh or series truncation is used. Exact signs
use arbitrary-width Python integers; the finite exhaustive families stop at
max-bit. Random vectors do not exhaust real coefficient space.

Exact cases have `count`, `violations`, witnesses and role/status. Dense cases
record dimension, sample/family count, residual and tolerance, plus any
witnesses. `complete` means execution completed and controls passed; it does
not mean every printed paper claim agreed. Review per-case discrepancies.
The `--levels`, `--cutoff` and `--max-bit` domains are independent.
