# Experiment guide

Experiment specification. Expected checks below describe the design; observed
results and their limits are recorded separately in [FINDINGS.md](FINDINGS.md).
Read the [paper summary](2606.27798v3.md) for source/version identity and the
[README](README.md) for commands. All suites use trusted CayleyKernel (CK)
products and test paper claims rather than CK itself.

## Cases and interpretation

| Runner case | Paper location | Inputs and measurements | Interpretation and limits |
| --- | --- | --- | --- |
| `real_involutions` | Theorem 1, (1)-(7), pp. 5-6; Corollary 1, pp. 6-7; Proposition 4(iv), pp. 10-11 | Bases of dimensions 1,2,4,8,16 by default; mu=-2,-1,1,2; a=0,b=+/-1. Separately evaluate (2)-(5), gamma squared, anti-multiplicativity, norms and traces. Basis pairs plus seeded normal probes. Reject a=1,b=1. Store a deterministic norm witness contrasting alpha and beta. | Agreement concerns these parameter families. It does not classify all possible parameters on a real base. The scalar witness disproves scalarity for beta; it does not numerically prove uniqueness of alpha. |
| `finite_dual` | Theorems 1-2, (1)-(5), (16)-(19), pp. 5-6 and 11-13; (6)-(7) | A=(Z/m)[epsilon]/epsilon^2, star(epsilon)=-epsilon; m=2,3,4. Enumerate all 16,81,256 parameter pairs per configuration. Store every candidate, constraint residual, direct map residual, acceptance decision, and accepted set. | Exhaustive within the stated free rank-two algebras. F2 tests 2-torsion; Z/4 with mu=2 tests noncancellability. Do not apply the simplifications of Propositions 1 or 5 to Z/4. |
| `shears` | Theorem 2, pp. 11-13; Propositions 6-7, pp. 13-15; Corollary 2, p. 15 | Real dual numbers, c=s*epsilon, d=r+v*epsilon, r cycling through -2,-1/2,1/2,2; mu2=+/-1, mu1=mu2*r^2. Test multiplicativity, both inverse compositions, and equation (27) for b2=+/-1. Store all real inputs. Perturb a1 by epsilon/2 as a negative control. | Exercises nonzero nilpotent shear terms and varying mu. The alpha branch has a1=0, while beta permits shifted a1. Finite samples do not classify all star-isomorphisms. |
| `matrix_example` | Example 1, p. 7 | Keep the printed commutator [E11,E12], its claimed LHS and actual RHS separate. Test the alternative [E12,E21]. Enumerate all b in M2(F2), M2(F3), with adjugate star, a=0,mu=1; compare the example's scalar parameter rule, Theorem 1 conditions, and direct involution criteria. | The printed-equality test expects disagreement; a pass reproduces the proof discrepancy. The replacement witness is a distinct check. The enumeration does not search nonzero a; a=0 follows algebraically from the corrected invertible-commutator argument. |
| `table1` | Proposition 8, Table 1, p. 15; fixed dimensions, p. 18 | Construct the twelve listed involutions on H, M2(R), C+C and R^4. Evaluate anti-multiplicativity on all 16 ordered basis pairs and squaring on the basis. Compute exact fixed dimensions from integer matrices. | Expected dimensions are 1,3; 1,3,3; 2,2,4,3; 4,3,2 in table order. This tests the listed representatives, not the construction maps in every branch or pairwise nonisomorphism. |
| `remark4` | Proposition 1, p. 7; Propositions 2-3, pp. 8-9; Remark 4, p. 18 | At M2(R) with transpose, test rotated symmetric involutory b matrices; adjugate star is the rejecting control. Form Cay(M2(R),1) with alpha, beta and the diagonal extra involution. Build the full linear systems for its nucleus, commuter and skew star-elements. Save singular values, tolerance, numerical nullity and exact integer nullity. | Investigates a nonstandard stage-three branch. Expected nucleus and commuter dimensions are one, skew star dimension zero. It does not settle all signs, branches or dimensions in Remark 4's open classification. |

## Exhaustive finite domains

The dual-number involution configurations are `(m,mu)` = (2,1), (3,1),
(4,1), (4,2). The isomorphism configurations `(m,mu1,mu2)` are (2,1,1),
(3,1,1), (3,1,2), (4,1,1), (4,1,2), (4,2,1), (4,2,2).
All c,d or a,b in the relevant algebra are included, with coordinates 0 to m-1.
There is no parameter cutoff. The matrix configurations enumerate all 16 b over
F2 and all 81 b over F3. Expected accepted counts in Example 1 are four and two,
respectively, with alpha=beta in characteristic two.

Every direct involution check uses a basis for gamma squared and every ordered
basis pair for anti-multiplicativity. Linearity and bilinearity extend these
identities over the whole free module. The isomorphism check directly tests
multiplicativity and computes the determinant of the full map matrix: a unit
determinant is equivalent to bijectivity over Z/m. It is evaluated separately
from the condition on left multiplication by d. This is not a search through
all linear involutions independently of the paper's parameter form.

For each accepted finite involution, norm and trace formulas are checked on the
four basis vectors and all their pairwise sums. They are homogeneous quadratic
and linear expressions; these probes determine their coefficients even in
characteristic two. Duplicate probes do not enlarge the mathematical coverage.

## Arithmetic, controls, and parenthesization

The generalized double always implements the printed p. 2 product. It is not
assumed to coincide with an engine product at the next dimension. Real standard
bases use CK directly. Dual-number products assemble three CK scalar products;
2x2 matrix products assemble eight CK scalar products. C+C uses batched CK
complex products, and R^4 uses scalar CK component products. These auxiliary
algebra definitions supply the paper's nonstandard examples.

All multi-factor expressions are parenthesized in code. Equation (6) uses
`(x*a)*star(y)`, `((b+1)*y)*x`, and `(y*y)*a`. The inverse uses
`(c*star(d_inverse))*star(y)` as printed on p. 13. In the shear case this agrees
with solving the triangular map because c is nuclear and a star-element.
Equation (27)'s conjugation is `(d_inverse*b2)*d`. No reassociation is used to
repair a failed check.

Real equality tolerance is `256*epsilon*base_dimension*max(1,|lhs|,|rhs|)`
in the infinity norm. The classification-condition tolerance uses
`256*epsilon*base_dimension*max(1,|c|,|b|)^4` for its bounded-degree expressions.
All recorded residuals are absolute maxima; the tolerance and the comparison
outcome are retained. Modular comparisons require zero residual after reduction.
Before modular reductions, every CK product is a scalar integer product of
magnitude strictly below 2^20, checked at input and output. Host integer-valued
sums are bounded below 2^40. Thus all such operations are exactly representable
at both requested precisions, conditional on the trusted CK scalar primitive.
No rounding of nonintegers to integers is allowed. The relation epsilon^2=0
is an exact quotient-algebra definition, not a numerical truncation of small terms.

Rank calculations use host NumPy float64 SVD regardless of product precision.
The threshold is `256*product_epsilon*max(matrix.shape)*max(1,sigma_max)`.
Reports retain every singular value. Separately, SymPy computes exact rational
rank on the measured, strictly integral matrices with entries below 2^20. A
numerical/exact rank mismatch is a failed check, not an adjusted tolerance.
The fixed-space matrices in `table1` are integer star-map matrices and use exact
rank directly.

GPU mode uses compiled CK products for every algebra multiplication, including
the scalar products in finite cases; no CPU product path is allowed. Host work
includes random input generation, casts, stars, sums, pair assembly, modular
reduction, real rotation matrices Q, determinants, SVD and exact ranks. This is
an arithmetic replay, not an end-to-end GPU implementation or performance test.
Small scalar transfers may dominate run time. Inputs are generated in host
float64, saved, and cast at each CK product. Sums are performed on the returned
host float64 values, so GPU FP32 does not model an entirely FP32 computation.

## Sampling and open questions

Default seeds use NumPy PCG64 with SeedSequence([seed, canonical case index]);
case selection does not change another case's input stream. Arrays are saved for
stochastic cases. The dimension list affects `real_involutions` only; samples
affect `real_involutions`, `shears` and rotated candidates in `remark4`. Other
cases have fixed exhaustive domains. The next-double rank calculations always
use the three stated configurations in dimension eight.

There is no continuum grid or infinite series to truncate. Finite sampled real
parameters, optional base dimension 32, and selected mu values are explicit
scope limits, not asymptotic evidence. Additional seeds probe numerical variation;
a dimension-32 scan extends the finite base range. Neither can settle the
higher-stage classification or isomorphism classes over arbitrary coefficient
rings. A useful future extension would enumerate stage-three real branches
from C+C and R^4; it is outside this suite.

## Reports and failures

Each fresh output directory contains `report.json` and `SHA256SUMS`. The report
records parameters, precision, RNG specification, arrays, dimensions, modular
domains, residuals, tolerances, candidate decisions, accepted sets, rank spectra,
checks, product counts, elapsed time, software versions and source/PDF hashes.
Each case also has a digest of its scientific content, excluding that digest
field. A passing run means its specified expectations held, including expected
negative controls; it does not mean every printed equality held.

The runner checkpoints after each case. Setup or case exceptions record their
class and stable failure code, without exception text or tracebacks that could
leak local paths. Completed prior cases remain available; an interrupted case's
partial internal rows are not retained. A force-kill can leave state `running`
and possibly `report.partial.json`; return those files too. A missing device or
compiled library produces a failed report and nonzero exit, never a skip or
CPU fallback. Output outside `validation-output/` and reuse of an existing run
directory are rejected before scientific work.
