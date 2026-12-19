# Experiment guide: 2205.07986v1

Status: CPU/GPU FP64 and successful GPU FP32 retry evidence reviewed. The
original FP32 attempt has no measurements and is preserved separately.
See [FINDINGS.md](FINDINGS.md) for the completed campaign interpretation.
Implementation: [experiments.py](../../../tests/papers/arxiv_2205_07986v1/experiments.py).
Runner: [run.py](../../../tests/papers/arxiv_2205_07986v1/run.py).

## Claim mapping and default scope

| Records | Paper location or extension | What is compared | Default scope |
| --- | --- | --- | --- |
| E1_eq4.4 | Theorem 2, (4.4), pp.8-10 | Literal three-branch exponent against trusted CK.twist | All ordered pairs at each level 1-8, dimensions 2-256 |
| E1_eq1.3_4.8 | Theorems 1 and 3, (1.3)/(4.8), pp.2/10 | Compact exponent, using the p.2 antisymmetry reduction when degrees are reversed | Same finite pairs; branch counts include boundary cases |
| E2_eq3.3 | Proposition 1, (3.3), pp.4-5 | Printed one-step recursion with ordinary trusted signs in every term | All finite pairs, decoded into lower indices and both top bits |
| E2_lemma5_eq4.1 | Lemma 5, (4.1), pp.7-8 | Trusted sign versus trusted truncated sign plus printed parity tail | Distinct positive finite pairs only |
| E3_eq5.4 | Proposition 2, (5.4), p.12 | Printed split recursion against Definition 7 applied to trusted lower ordinary products | All finite pairs, last step split only |
| E3_eq5.8 | Theorem 4, (5.8), p.12 | Explicit ordinary exponent plus top-bit overlap versus Definition 7 | All finite pairs, including zero and diagonal |
| D1_definition3_printed_XOR | Definition 3, p.4 | Literal constant coefficient `2^n` versus stated XOR operation | All 16 pairs of two-bit indices |
| D2_eq5.9_penultimate | Proof of Theorem 4, (5.9), p.12 | Literal arguments A+2^n,B+2^n versus preceding expression | Lower levels 0-3, all lower indices and top-bit choices |
| D2_eq5.9_with_bit_factors | Proposed correction of that proof line | Restore the argument factors a_n,b_n; compare separately | Same D2 pairs |
| E4_large_index_formula | Extension of (4.4)/(4.8) to sparse indices | Both printed formulas versus trusted CK.twist, in both operand orders | 32,128,1024,4096-bit cutoffs; 128 draws in each of three families |
| E5_associator_and_split_invariance | Extension of (3.2)/(5.8) | Literal associator parity and split invariance versus `CK.basis(CK.basis(a,b),c)` and `CK.basis(a,CK.basis(b,c))` with signed one-based labels | Exhaustive basis triples at levels 1-4, dimensions 2-16 |
| E6_dense_ordinary | Bilinear extension of (3.2)/(4.4) | Paper-table contraction versus trusted dense ordinary product | Levels 3-8, 8 samples at each level |
| E6_dense_split | Bilinear extension of (5.8), with Definition 7 CPU reference | Split paper-table contraction versus assembled CPU split product or complex-lift device split product | Same levels, inputs and samples as ordinary |
| C1_highest_bit_degree | Negative control for Definition 4, p.5 | Deliberately substitute highest-bit degree in (4.4) | Same finite pairs; detection required at levels >=3, smaller levels disclosed as controls with no required power |
| C2_omitted_split_flip | Negative control for (5.8) | Deliberately omit the top-bit overlap | Same finite pairs; detection required at every level |

E1 records include the separately supplied zero and diagonal cases from p.2.
Their branch counters distinguish those from theorem-domain pairs. E2's
recursion uses only the last step at each requested level; it is a test of
the paper's expression, not a reconstruction or test of CayleyKernel.

For E4, `index_bits` is an upper cutoff, not a promise that every draw has
exactly that length. Families are uniform bits, common nonzero low prefixes
with a controlled first differing bit, and a high-valuation first operand
paired with an odd second operand. Each pair is reversed and evaluated by
both formulas. At 4096 bits the implied algebra has dimension up to
`2^4096`; only scalar integer indices and signs are stored. There is no
floating point truncation in E1-E5. Their finite cutoffs are coverage limits.

## Arithmetic and parenthesization

Exact exponents are Python integers reduced modulo 2. Every exact comparison
has tolerance zero. Degree of zero is never evaluated. No basis products or
elementary Cayley-Dickson properties are being tested as independent targets.
CayleyKernel is the trusted reference, so agreement is conditional on that
primitive and the stated basis convention.

E5 compares `((e_a*e_b)*e_c)` and `(e_a*(e_b*e_c))` without reassociating.
Only the relative sign is compared; both expressions have output index
`a XOR b XOR c`. The split-associator prediction is a deduction from (5.8),
not a theorem explicitly printed in this paper.

CPU E6 ordinary products use `CK.cpu_multiply`, which computes real float64
products. CPU split products, writing x=(a,b), y=(c,d), use exactly

```text
upper = CK.cpu_multiply(a,c) + CK.cpu_multiply(conjugate(d),b)
lower = CK.cpu_multiply(d,a) + CK.cpu_multiply(b,conjugate(c))
```

Here "upper" denotes the first coefficient block; the second block contains
the adjoined-generator coefficients. Conjugation of each lower vector negates
its nonscalar coordinates. All four products are host calculations.

GPU mode requires CuPy, a device and a loaded compiled library. Ordinary
products call `CK.multiply` on real CuPy arrays. Split products use the
host-constructed phase vector P with entries 1 in the first half and i in
the second half, and compute

```text
device_result = CK.multiply(device(x*P),device(y*P))
host_split_result = host(device_result)/P
```

That product is complex64 for the FP32 scan and complex128 for FP64. The
split route follows from P_A*P_B/P_(A XOR B)=-1 exactly when both top bits
are set. The compiled ordinary kernel remains a trusted primitive; this
companion is not testing its complex implementation. Nonzero imaginary
residue after the inverse phase is recorded and checked.

All paper signs, reference contractions, seeds, input generation, casting,
phase construction, device-to-host transfer, error reductions and JSON
serialization are host work. E1-E5 execute only in CPU mode. A GPU report
does not imply GPU execution of large integer or associator experiments.
No performance or throughput conclusion is drawn from elapsed wall time.

## Numerical error budget

Dense inputs use NumPy PCG64 with per-level seed `seed+1009*level`. Sample
indices cycle through small integers in [-2,2], normalized Gaussian vectors,
and `(1+g)*(1+(-1+2^-20)*g)` near a split null pair. Repeated near-null
samples are intentional deterministic controls, not independent random
draws. Both product variants use identical source inputs. Each record saves
the hash of the original little-endian float64 input bytes and of the
precision-rounded input bytes; corresponding CPU/GPU original hashes must
match when seeds/scopes match.

The paper-table contraction uses the actual rounded inputs, with host
`longdouble` accumulation. The report records that type's mantissa bits;
some platforms provide no extra precision beyond float64. At coordinate k,

```text
mass_k = sum_i abs(x_i*y_(k XOR i))
budget_k = 16 * dimension * eps(precision) * max(1,mass_k)
```

The criterion is absolute error <= budget_k, finite values, and imaginary
residue <= max_k budget_k for the split device lift. Reports save maximum
absolute residual, maximum residual/budget, and minimum/maximum budget.
Reference magnitudes and relative maximum errors are also saved (the latter
is undefined and stored as null for an exactly zero reference). Nonfinite
measurements are saved as failed records, with null values rather than
nonstandard JSON NaN/Infinity tokens.
This conservative summation allowance accommodates multiplication rounding
and complex lifting; it is not a proven error bound for arbitrary kernels.
Near zero it can permit large relative errors, especially in FP32. Passing
does not establish relative accuracy, stability at all dimensions, or an
arbitrary-precision result. Dense dimensions are finite exact coefficient
spaces, not discretizations of a continuous model; casting and summation
are their only numerical approximations.

## Reading outcomes

For printed claims, proposed corrections and extensions, any mismatch is a
failed record. For discrepancy regressions D1/D2, a pass requires a literal
mismatch, and witnesses retain both evaluated values. Such a pass reproduces
a discrepancy; it does **not** confirm the printed line. Negative controls
must detect their deliberate mutations where required. Exact witnesses are
bounded to the first eight per record, while mismatch totals cover all
comparisons. Very large witness integers are serialized as decimal strings.

The report runner continues after scientific mismatches and returns status
1 at the end. Infrastructure exceptions produce status 2 and retain partial
records. An unexpected disagreement in E1-E6 is an investigation result,
not grounds to alter the paper formula until the report has been examined.
