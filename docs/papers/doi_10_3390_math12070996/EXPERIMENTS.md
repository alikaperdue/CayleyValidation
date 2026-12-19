# Experiment design and equation mapping

All page numbers are article pages (PDF page = article page + 1).
The [summary](10.3390_math12070996.md) records the exact reviewed PDF.
Executable sources: [experiments.py](../../../tests/papers/doi_10_3390_math12070996/experiments.py),
[runner](../../../tests/papers/doi_10_3390_math12070996/run.py), and
[CPU regressions](../../../tests/papers/doi_10_3390_math12070996/test_experiments.py).

## Cases

| Case | Printed target | Investigation and controls | What a pass means |
| --- | --- | --- | --- |
| `parentheses` | Section 3, (12)-(16), pp. 3-4 | Enumerate all 81 operand quadruples for X=B={0,1,2}, addition a+2b mod 3, multiplication ab mod 3, h=id, t=-id; four actions ab,a+b,a-b,ab mod 3. Compare literal assembly with a separate expression tree. Include a reassociation witness. | Transcription/control agreement and preservation of nonassociative grouping; no general associativity assertion. |
| `classical` | Section 4.1, (18)-(23), p. 5, compared with (2), p. 3 | Exact unit witness in every requested base dimension; seeded integer samples compare (13) with the deduced expansion below and measure its difference from (2). Test a nonassociative witness for (23). | The discrepancy is reproduced and the literal implementation agrees with its expansion. It does **not** confirm the classical-specialization claim. |
| `vectors` | Section 4.2, (24)-(26), p. 6 | Four planar angles 0, pi/2, -pi/2, pi, each with scalar pairs (1,2),(-1,-2),(-1,2). Nonnegative unsigned-angle controls, negative-scalar/sign witnesses, quaternion vector-part comparison to (25), and random norm-formula controls. | Agreement on the restricted controls and reproduction of sign obstructions under the declared zero fourth action. |
| `complex_closure` | Section 4.3, (27)-(31), pp. 6-7; arbitrary dimensions in Section 3 | Exact rational nonzero inputs producing a zero velocity in (27), zero mass in (31), zero B-average, and pole in (30). Static map-type audit. Separate C x R construction with t=h=0 and only tensor1=complex multiplication. | Closure/type obstructions are reproduced; the separate three-dimensional extension agrees with direct-product multiplication. |
| `interval` | Section 4.4, (32)-(34), p. 7 | Singleton identity maps f=g=1; exact N-by-N term-count partial sums for both denominator readings; zero-link denominator; explicitly modified geometrically weighted partial sums with a tail bound. | Printed-series/range obstruction and extension bound are reproduced. No convergence inference is made from finite samples. |
| `partitions` | Section 4.5, (35)-(37), pp. 7-8 | Exact integer-valued functions on finite partitions, positive/zero/negative minima, seeded samples, literal double conjugation versus its formula, positive-minimum counterexample, and min-zero restriction. Static upper-bounded infinite-domain obstruction. | Reproduction of the involution obstruction, its algebraic description, and a restricted extension; no global involution assertion. |

Row kinds separate `implementation_control`, `deduction_control`,
`restricted_agreement`, `discrepancy_regression`, `measurement`, `extension`,
and `static_scope`. Measurement rows never enforce equality. Their numerical
residuals are interpreted in [FINDINGS.md](FINDINGS.md). A static-scope row records a
mathematical/type audit, not an executed universal test.

## Literal product and grouping

Write q1=x tensor y, q2=x tensor c, q3=b tensor y, q4=b tensor c,
and r1=h(x)h(y), r2=h(x)c, r3=b h(y), r4=bc. The code evaluates

```text
u = ((q1+t(r1))+(q2+t(r2))) + ((q3+t(r3))+(q4+t(r4)))
v = ((h(q1)+r1)+(h(q2)+r2)) + ((h(q3)+r3)+(h(q4)+r4))
```

Each `+` uses the appropriate X or B operation. This retains all printed
binary grouping; it is never a left fold. Equation (12)'s specialization
is tested as (23), rather than replacing it by componentwise addition.

For Section 4.1 let a=x, d=c, and use a bar for conjugation. The deduced
literal product compared in `classical` is

```text
u = a*y - bar(a)*bar(y) - bar(a)*d - bar(y)*b - bar(d)*b
v = (bar(y)*bar(a)+bar(a)*bar(y)+bar(a)*d)
    + (y*bar(b)-bar(b)*y+b*bar(y))
    + (bar(d)*bar(b)-bar(b)*d+b*d)
```

Every multiplication displayed here is binary. Sums in this derived
expression are ordinary vector sums. This is a deduction from the printed
actions; it is not a replacement product attributed to the authors. The
target from (2) is `(a*y-bar(d)*b, b*bar(y)+d*a)`, built from base CK products.
The unit witness has no rounding or basis-sign ambiguity.

## Missing specification and domain issues

For Section 4.2 the code explicitly chooses tensor4(b,c)=0. The paper
does not specify it. Then, with h(x)=||x|| and t=0, (16) deduces

```text
v = ||x cross y|| + ||x||*||y||
    + (|c|+c)*||x|| + (|b|+b)*||y|| + b*c.
```

The comparison with (24) is conditional on this completion. The signed-angle
test diagnoses the paragraph after (26); an ordinary angle between vectors
lies in [0,pi]. Random samples test the norm expression without computing
angles or dividing by small norms. The vector part in (25) is evaluated in
standard scalar-first quaternion coordinates with an explicit cross product.

Section 4.3's maps reverse the names and types of Section 3. This suite
does not silently swap them and report a total composite construction.
Fraction witnesses in the real subset of C* suffice for the displayed
closure obstructions. The separate C x R extension has product
`(z,b)*(w,c)=(z*w,b*c)`; it supports the possible non-power-of-two scope,
not the disputed C* example. Its addition is componentwise by (12).

For finite partitions set M=max(0,max f), exactly as the paper's smallest
nonnegative upper bound requires. The literal conjugate is M-f, and

```text
T(T(f)) = f + max(0,M-min f) - M.
```

Since M>=min f, this reduces to f-min f for all finite-partition functions,
including those with negative values. Functions with min f=0 therefore
form an involutive restriction. That class is not closed under (35) or
(36): f=[0,5] and g=[5,0] have minimum zero, while their sum and pointwise
maximum both have minimum 5. The Stage 1 guide's contrary closure claim
was incorrect. [FINDINGS.md](FINDINGS.md#function-conjugation-and-a-correction-to-the-stage-1-guide)
explains the stronger structural obstruction from requiring closure and
involution simultaneously. These are host deductions from returned operands,
not additional device experiments.
Piecewise constant functions on finitely many nonempty regions of C are
exact functions, not a mesh approximation. The upper-bounded function
`f(z)=-floor(|z|)` supplies a separate unbounded-below obstruction: T(f)
has no finite upper bound, so the proposed restricted class is not preserved.

## Truncation and explicit extension

In `interval`, N means n,m=0,...,N-1. Constant singleton orbits make each
ordinary-denominator summand 1/2; the program uses the exact term count,
not N^2 redundant CK launches. Ordinary summation is used outside the
denominator. Replacing the denominator by the paper's interval average
doubles every term. No interpretation of an unspecified infinite magma
fold is claimed. The N^2 growth is an analytic deduction; partial sums
illustrate it. There is no discretization error or empirical convergence rate.

The extension multiplies each term by 2^(-n-1)2^(-m-1), assigns zero when
both original inputs vanish, and uses an ordinary denominator. For constant
one links its square partial sum is `(1-2^-N)^2/2`, with limit 1/2 and tail
bounded by 2^-N. In general each nonnegative term a*b/(a+b) is <=1/2;
the normalized geometric weights supply convergence and interval range.
These added conventions change (34); passing this row confirms only the
modified example. Complement/reversed bijections can be involutive at the
link level, but this does not repair the printed product's convergence.

## Arithmetic, precision, and GPU scope

CPU CK calls use FP64 through `cpu_multiply`; no CUDA device is queried.
GPU CK calls use the requested FP64 or FP32 through `multiply`, on CuPy
device arrays. Device and compiled-library checks are mandatory; errors
produce failed reports and nonzero exits, with no CPU product fallback.
The same seed and canonical case index generate the same host inputs.
FP32 quantizes inputs to the multiplication dtype; reported input arrays
are the original host inputs. Subsequent host calculations use FP64.

All addition, subtraction, conjugation, norms, modular arithmetic, Fraction
arithmetic, division, RNG, pair assembly, and reporting remain on the host.
Closure witnesses, type audits, and function conjugation are entirely
host-side; the three-dimensional extension inside `complex_closure` does
use CK products. No GPU speedup or end-to-end GPU implementation is claimed.

Bounded integer witnesses and rational arithmetic use zero tolerance.
The largest classical scan has base dimension 64, coefficients in [-2,2],
and pairwise products/sums well below 2^20; these integral quantities fit
both FP32 and FP64 exactly. Random real comparisons use
`512*eps(dtype)*number_of_output_components*max(1,|lhs|,|rhs|)`.
Residuals and tolerances are saved per numerical row. This is a conservative
finite-precision diagnostic, not a rigorous interval-arithmetic bound.
Increasing dimensions or seeds cannot eliminate the need for proofs.

## Report contract

The runner checkpoints `report.json` and `SHA256SUMS` in an exclusively
created directory under ignored `validation-output/`. Each numerical row
records operands, compared values, residual, tolerance, and expectation.
Exact domain obstructions record inputs, offending value, and reason;
static audits are explicitly distinguished. Parameters include seeds,
samples, precision, base dimensions and cutoffs. Versions, Git heads and
dirty flags, content hashes and source snapshots record the working sources
even when a checkout has uncommitted changes. Compiled binary hashes identify
the eligible native implementations; binary paths are not serialized.

Existing directories are refused. Cases checkpoint separately and failures
retain completed cases. Catchable errors record an exception class and a
failure code, without exception strings or raw tracebacks that could expose
local paths. Uncatchable process termination may leave `state=running`;
return that incomplete report as well. A failure while importing dependencies
occurs before report creation; provide its missing-dependency message without
personal path information if no report was created.

Reports contain no hostnames, usernames, working directories, environment
variables, Git remotes, or unrelated workspace file inventories. Source paths
in manifests are logical relative labels. Original raw runs remain local.
The [public package](../10.3390_math12070996/results/README.md) retains reviewed scientific extracts,
measured execution-source snapshots, checksums, and report identities;
historical Stage 1 documentation snapshots and raw transcripts are excluded.
The [review tool](../../../tests/papers/doi_10_3390_math12070996/review.py) audits
the campaign without executing experiments or making device calls.
