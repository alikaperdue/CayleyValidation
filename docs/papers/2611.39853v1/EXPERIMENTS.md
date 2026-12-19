# Experiment guide: 2611.39853v1

Status: reviewed CPU/GPU FP64 evidence is available; interpret measurements through
[FINDINGS.md](FINDINGS.md). [Run instructions](REPRODUCE.md) describe all
parameters and output files. Page numbers refer to the reviewed PDF's
printed pages, which coincide with its PDF page indices plus one.

| Case | Paper location | Computation and controls | What the result can establish |
| --- | --- | --- | --- |
| `split` | Lemma 2.3, Eqs. 2.7-2.8 (pp. 6-7); Theorem 3.2, Eq. 3.1 (p. 9); Algorithm 3.3, Prop. 3.4 (pp. 10-11) | Printed WHT split versus exact formal loop-basis convolution; even, odd, near-even, near-odd, Gaussian, uniform, dynamic range, zero, and cross-ideal inputs | Agreement of finite real products with the printed decomposition; residuals and conditioning of the split |
| `central` | Eq. 4.1 (p. 12), Eq. 4.2 and Theorem 4.2 (pp. 13-14); row formula before Lemma 4.3 (p. 14); Algorithm 4.6 (p. 16); factor interchange (p. 13) | Same families over `Q_n*Q_m`; trusted CK row products `U_p*V_r`, weighted by outer signs; exact reference uses product signs from both factors; transpose both basis axes and swap n,m | Finite product/decomposition and interchange checks; preserves row multiplication order; does not execute Algorithm 4.4 |
| `chains` | Section 6.4 (pp. 26-28), last paragraph | Exact reference to each stored-input left-nested chain of 4 or 8 Gaussian factors; compare conversion after each product with split coordinates retained until the end | Error comparisons for our implementation; does not reproduce the paper's 712 real or 672 complex chains or assert universal superiority |
| `characteristic2` | Proposition 5.1 and proof (pp. 18-20) | Exact F2/F4/F8; `x*x` commutes with every basis element and has all three associators zero for every ordered basis pair; both cube brackets and all five fourth-power brackets; exhaustive F2 idempotents at loop order <=8 | Exact results on sampled x, all basis pairs at those x, and complete smallest F2 algebras; no general proof over all x or fields |
| `lifting` | Lemma 5.2 (p. 20), Algorithm 5.3 and Proposition 5.4 (p. 21) | Odd-prime split in `E=Fp[t]/(t^(2k-1))`, recovery of integer polynomials, reduction modulo 2 and f; compare exact direct field product; all-ones-polynomial bound saturation; separate unsafe-prime control | Finite lifting identities and necessity of a sufficient no-wrap condition; not original binary-field complexity |

## Conventions and scope

A loop vector is `[a_0,...,a_(D-1),b_0,...,b_(D-1)]`, for positive and
formal negative basis labels. CK uses signed one-based labels; the adapter
adds one to each zero-based paper index before requesting a basis product.
No basis-sign or kernel correctness assertion is part of this suite.

All pair products are binary. The tensor formula is
`sum_(p,r) sigma_n(p,r) e_(p xor r) tensor (U_p*V_r)`;
`U_p` always comes from the left operand. Chains mean
`(((x1*x2)*x3)*...)`; the characteristic-two case independently evaluates
`((xx)x)x`, `(x(xx))x`, `(xx)(xx)`, `x((xx)x)`, and `x(x(xx))`.
The centrality test checks `(sa)b=s(ab)`, `(as)b=a(sb)`, and
`(ab)s=a(bs)` for `s=x*x` and every basis pair a,b.

Default real levels are n=1,...,6 (D=2,...,64); central pairs are
(1,2), (2,2), (2,3), (3,3). Each family has four pairs per domain.
Chain levels are the requested levels intersected with 1,...,4.
The host finite-field cases always use levels (1), (2), (3), (1,1), (2,2),
with four random pairs/vectors per degree. Lifting adds one bound-saturating
pair per degree. These fixed domains are saved in report parameters and
are unaffected by `--levels` or `--pairs`.

F2, F4 and F8 use polynomial bits `0b11`, `0b111`, `0b1011` respectively;
field elements are binary integers encoding polynomial coefficients, with
XOR addition. All field, polynomial and modular arithmetic is exact Python
integer arithmetic on the host. Choosing `phi=t^(2k-1)` exercises the paper's
allowance for a monic polynomial that need not be irreducible. The signed
component uses trusted CK basis signs, with exact quadratic contraction
instead of the author's scalar schedule.

The unsafe-prime control uses Q1, k=1, all four input coefficients equal to
1, and p=3 <= 2kD=4. Each integer output is 4, so premature reduction to
3 changes its parity. A passing `unsafe_prime_detects_wrap` check reproduces
this deliberately invalid-lift discrepancy; it does not confirm a formula
outside its assumptions or refute the printed lifting algorithm.

## Precision and error accounting

CPU multiplication uses float64. GPU products explicitly use float64 or
float32, with no CPU fallback. Input generation is PCG64 with a separate
`SeedSequence([seed, canonical_case_index])` per case; selection order does
not change a stream. Float64 CPU and GPU runs with matching parameters
must have the same input hashes. Float32 input hashes can differ because
the same generated inputs are quantized. Each precision has its own exact
reference to the **stored**, quantized inputs.

A dyadic input coefficient is converted to an integer times a common
power of two. Exact convolution uses Python integers and trusted loop tables.
Exact reference numerators are saved as decimal strings, with a common
power-of-two denominator; differences from the computed outputs are formed
as exact Fractions before converting the error to float64. This avoids
measuring solely against an already rounded reference. All input vectors,
outputs, and exact references are retained in the report.

For pairs the paper's Section 6.1 diagnostic is generalized to selected
precision: `max_abs_error <= 256*u*D*||x||2*||y||2`, where
`u=eps(dtype)/2`. The report also saves L2 error, `eta`, the product norm,
and relative product error. At zero operand scale or zero exact product,
the corresponding undefined ratio is JSON null; a zero-scale pair must
have zero error. Small-product relative errors can be large while operand
normalized error stays small. No global accuracy bound is inferred.

Chains save both methods' exact-reference errors. Their broad diagnostic
threshold is `256*u*length*D*(2D)^((length-2)/2)*product(||xi||2)`;
this is an engineering guard, not a proved bound or a paper claim. Assess
the recorded errors and comparison counts rather than treating a passing
chain threshold as evidence that one method is superior. Exact field checks
use zero tolerance. Factor-swap comparisons allow twice the pair threshold.

Near-even/odd perturbations have scale 2^-45 in float64 or 2^-18 in float32.
Dynamic-range factors independently use powers 2^-20 through 2^20. These
are finite stress families, not an exhaustive worst-case search. No infinite
series is truncated and no spatial/time discretization is used. Level caps
(n<=8, n+m<=8, chain n<=4) bound exact-reference cost; binary-field degree
and domain limits bound exhaustive tests. Conclusions must retain those caps.

## GPU disclosure and untested claims

GPU mode calls compiled `CK.multiply` for every requested signed CD product,
including each central tensor row pair. WHTs, coordinate changes, tensor row
accumulation, norms, input generation, exact references and all finite-field
work stay on the CPU. This is a hybrid algorithm experiment, not a GPU
benchmark of pycdloop. Reports save device model, runtime, driver, library
hash, ABI, call count and number of product vectors; device UUIDs and local
paths are omitted. A GPU run with no compiled calls fails.

The report's elapsed times are operational diagnostics. They include Python
and exact-reference work and cannot be compared with Tables 1-3.
Theorem 2.1's schedule, Algorithms 4.4's schedule extension, asymptotic
storage/operation counts, minimal bilinear ranks, complex coefficient
accuracy, more than two central factors, and Section 7's open complexity
questions are not experimentally settled by this companion.

Returned-run status: both FP64 reports are complete and reviewed. The original
FP32 report saved only the exact host cases; its floating cases failed JSON
serialization. The live companion fixes metric scalar serialization, with CPU
regressions for that path. No repaired GPU FP32 result has been measured or
inferred. See [Findings](FINDINGS.md) and [evidence](results/README.md).
