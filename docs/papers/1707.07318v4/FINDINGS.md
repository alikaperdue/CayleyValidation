# Findings

Three returned machine-readable reports were reviewed: CPU FP64, GPU FP64,
and GPU FP32. Each contains 148 records and completed without control
failures: **444 records total**. The terminal's `complete` lines alone would
not establish these findings; the JSON measurements, parameters, source
identities, checksums and witnesses were checked directly.

[Public evidence and source snapshots](results/reviewed-baseline1/README.md) ·
[Paper summary](1707.07318v4.md) · [Experiment mapping](EXPERIMENTS.md) ·
[Reproduction](REPRODUCE.md) · [Verification](VERIFICATION.md).

## Scope and source identity

All three runs used seed 170707318, dimensions 8/16/32, eight random samples
per dimension and law, index cutoff 64, and exhaustive-family max-bit 6.
All recorded source hashes and Git identities match across runs; the source
hashes also matched the available files when reviewed. Both checkouts were
recorded dirty, so Git commits alone do not identify the measured code.
The evidence includes measured source snapshots with their recorded hashes.
Import-only supplemental files are explicitly labelled review-time copies;
the original runner did not fingerprint those files.

The GPU reports identify an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0,
CUDA runtime 12090, kernel ABI 5 and the same compiled-library SHA-256.
Python is 3.14.3, NumPy 2.5.5 and CayleyKernel 0.3.0. The compiled binary's
hash is retained, but the binary is not published. No GPU experiments were
rerun during review. Raw reports remain unchanged in ignored local storage;
public extracts omit unused support-file metadata and host-work prose, while
retaining every measurement and the original report checksums.

The exact sign scans inside GPU reports ran on the host. They repeat the
same exact experiment, not independent device evidence. Device evidence
comes from recursive dense laws whose quaternion leaves call CayleyKernel
on CuPy arrays; host Python schedules the recursion. This is not a benchmark
of a full-dimension GPU multiplication kernel.

## Agreement with specific paper claims

- Sections 7-8: enumeration of the displayed 32 candidates gives the stated
  16 initial survivors and the eight listed finite cyclic-sign survivors.
  This supports the elimination inside that candidate class, not a theorem
  excluding other polynomial constructions.
- Section 9 and Sections 13-14: all eight transpose relations, successor
  rules, four parity cells and literal Table 14.1 blocks agree on their
  tested domains. Per law: 4,096 transpose pairs, 1,860 successor checks,
  4,096 Section 13 cells and 4,096 block cells. The seven Section 10 Fano
  triples also agree for every law. Graphics were not pixel-compared.
- Section 16: the independent P2 tree agrees on 4,096 pairs below cutoff
  64, and the printed `(93,37)` example gives sign -1 and XOR index 120.
- Equation (16.1): all 1,323 positive-index pairs in the printed ratio
  regions agree. The diagonal endpoint `q/p=1` is correctly negative;
  no correction to (16.1) is indicated. The separately restricted open
  interior contains 1,260 agreeing pairs.
- Equations (16.2)-(16.4): all 1,818 cases per family agree, exhaustively
  using `0<=r,s<2^n` and `0<=n<m<=6`. These index families have their own
  bit cutoff and can reach index 127, independently of the 64-pair-table cutoff.
- Section 11: all six dimension-eight zero-divisor-family cases vanish
  for each of P1, P2 and their transposes. The same factors give nonzero
  products for the P0/P3 negative controls. The eight tested Moufang
  samples vanish for each of the four octonion laws, while all eight
  violate the identity for each pseudo law.

## Printed disagreements and corrected formulas

The p.15 formulas were tested literally, separately from the proposed repairs.
Let `w=omega_3`, an applicable instance of the products in Section 12.2.4.
The two rows each check all `0<=r,s<32` (1,024 cases).

| Formula | Literal disagreements | Explicit witness | Corrected right-hand side |
| --- | --- | --- | --- |
| (12.13), `w(2r,2s+1)=w(s,s)w(r,s)` | 62 | `r=0,s=1`: actual `w(0,3)=+1`, printed RHS `-1` | `w(r,r)w(r,s)` |
| (12.14), `w(2r+1,2s)=w(r,s)` | 930 | `r=1,s=2`: actual `w(3,4)=-1`, printed RHS `w(1,2)=+1` | `w(s,r)` |

Each proposed correction has zero disagreements on all 1,024 cases. A passing
correction regression reproduces the correction; it **does not confirm the
printed formula**. These scans are exact host computations in all three runs.

The corrections also follow directly from the displayed binary products:
(12.13) conjugates `e_r`, while (12.14) contains the reversed product
`e_s e_r`. This is a mathematical deduction from those expressions, separate
from finite evidence. The counts have a simple explanation: (12.13) differs
when exactly one of r,s is zero, giving `2*31=62`; (12.14) differs on distinct
positive r,s by anticommutation, giving `31*30=930`.

Other textual issues described in the summary, including “group” versus
nonassociative loop, are editorial deductions; this investigation does not
claim a complete erratum audit.

## Extensions and exact witnesses

The Section 11 zero-product family remains zero for all tested pseudo-law
pairs in dimensions 16 and 32: respectively 42 and 210 pairs per law.
Thus 1,032 products across the four pseudo laws and three dimensions vanish
per run. All 1,032 corresponding P0/P3-family negative controls are nonzero,
with maximum coefficient magnitude 2. This does not say those higher
P0/P3 algebras have no other zero divisors.

The sampled Moufang identity is explicitly
`(x y)(z x) = x((y z)x)`. All eight samples violate it for every law in
dimensions 16 and 32. These are extensions beyond the octonion distinction,
not counterexamples to the paper's dimension-eight classification. The
largest retained residual magnitude is 4,538 (P2, dimension 32).

For an explicit dimension-eight P1 counterexample, in shuffled coordinates:

```text
x = [2,1,2,2,-1,0,2,-1]
y = [2,0,0,-1,-2,1,-2,-2]
z = [1,2,0,2,2,-1,-2,2]
(x y)(z x) - x((y z)x) = [-60,0,156,-26,72,-310,96,-116]
```

The retained largest-residual witness for each nonzero Moufang row was
recomputed using exact integer contraction of the paper-law sign model:
20 witnesses per report, all matching exactly. CPU/GPU FP64 measurements
are identical throughout. GPU FP32 preserves every integer measurement and
retained witness, after accounting for its different reporting tolerance.
This is evidence for these bounded inputs, not universal FP32 exactness.

## Numerical accuracy and limitations

All 24 integer dense-product control rows per run have zero residual.
Gaussian-input controls compare rounded inputs against FP64 host contraction.
Their largest absolute errors across the eight laws are:

| Dimension | CPU FP64 | GPU FP64 | GPU FP32 |
| --- | --- | --- | --- |
| 8 | 2.220446049250313e-16 | 2.220446049250313e-16 | 1.2099121526887302e-7 |
| 16 | 2.220446049250313e-16 | 2.220446049250313e-16 | 5.871792085887506e-8 |
| 32 | 2.7755575615628914e-16 | 2.7755575615628914e-16 | 7.021937992179872e-8 |

The tolerances are `dimension*2e-12` for FP64 and `dimension*2e-5` for FP32;
all controls pass. These are conservative absolute thresholds, not measured
relative-error guarantees. FP32 references use FP32-rounded operands, so
input quantization relative to the original Gaussian draw is excluded.
No timing or speedup claim follows from these reports.

The finite tree/ratio/family scans do not prove unbounded claims. One seed
and eight vectors per dimension do not establish identities for all real
inputs; explicit exact nonzero witnesses can disprove them. Passing sampled
Moufang controls do not prove octonion isomorphism. Infinite-sequence products,
continuity, all possible doubling polynomials, all textual equations and
all graphical properties remain outside scope. Wider scans in the guide are
optional future work; no further run is needed to support the conclusions above.
