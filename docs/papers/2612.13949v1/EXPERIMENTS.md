# Experiment specification

Status: **Completed; CPU/GPU evidence reviewed**. See the
[findings](FINDINGS.md) and [evidence index](results/README.md) for observed
results and the distinction between paired runs and CPU-only supplements.
Read the [summary](2612.13949v1.md) for notation and source identity, and the
[reproduction guide](README.md) for commands.

## Case-to-claim map

| Runner case | Printed target and pages | Measurements and controls |
| --- | --- | --- |
| `blocks` | Proposition 3.2; Corollaries 3.3-3.9, pp.4-7; Lemma 4.1, pp.9-10 | Full left/right residual-operator direct sums for base dimensions 2,4,8,16; orders 2 and 3. Adjoint transpose equality. At order 2, the J-based trace-reflection operator equality. Integer random entries expose sign, conjugation and side errors. |
| `examples` | Introduction p.2; Examples 3.11 pp.8, 3.14 pp.8-9, 5.2 pp.11-12, Section 5 final paragraph p.12, 6.7 pp.14-15, 6.10 p.16, 6.12 pp.17-18 | Nine printed eigenvectors, their residuals, base and doubled nullities; explicit exclusion of the similar and conjugate values in Section 5. Ordinary quaternionic eigenvector controls for 3.14 and 6.10. Quadratic form -3 in 6.7. |
| `sphere` | Example 5.2, pp.11-12; Proposition 6.9 / Example 6.10, pp.15-16 | A circle of similar pure unit quaternions for 5.2, containing the two isolated hidden values; a different circle in the Hermitian hidden-right sphere, including ordinary real endpoints. Base/doubled SVDs at every point. |
| `cubic` | Proposition 6.11, p.17 | Direct Moore cubic coefficients for random Hermitian order-3 matrices; coefficient difference `[0,0,0,4 tau]`. Alternating complex-subalgebra tau=0 controls and generic inputs. Spectral polynomial residuals with evaluation-scale normalization. |
| `higher_order` | Lemma 6.5 equation (6.1), Proposition 6.6, pp.14-15; Question 6.13(1), p.18 | Hermitian orders 4,5,6 by default; real, complex, generic and embedded-6.7 families. Exact characteristic polynomials, common factors, distinct hidden real counts, numerical spectra, quartet spreads, positivity margins through saved eigenvalues, and a sampled quadratic form split. |
| `nonreal` | Example 6.12 / Question 6.13(2), pp.17-18 | Circle `lambda=cos(theta)i+sin(theta)j`; both residual nullities and normalized candidate vectors when numerically hidden. Eight affine/automorphism transforms of 6.12 test a deduced family; no expected outcomes are imposed on unprinted circle points beyond the -i anchor. |

For order-3 polynomials, a1,a2,a3 are the **lower** entries M21,M31,M32,
as in the rendered Proposition 6.11. The determinant uses
`Re((M12*M23)*M31)`. In Example 6.7 the printed vector is
`bar(w) ell=(ell,-i ell,-j ell)`, with `w=(1,i,j)`; omitting that bar changes
the experiment. The two Example 5.2 eigenvectors use `1+k`, as printed on p.12.

## Residual operators and arithmetic

For fixed lambda in A, K_L maps x to `Mx-lambda*x` and K_R maps x to
`Mx-x*lambda`. Each block is constructed by applying trusted CK multiplication
to every basis vector. Thus the experiments concern the paper's eigenvalue
equations, not whether CK's primitive multiplication is correct.

The doubled coordinates are interleaved `(u_i,v_i)`. A signed permutation S
changes them to `(all u_i, all bar(v_i))`. Proposition 3.2 predicts

```text
S K_L(CD(A),M,lambda) S^-1 = diag(K_L(A,M,lambda), K_L(A,bar(M),bar(lambda))),
S K_R(CD(A),M,lambda) S^-1 = diag(K_R(A,M,lambda), K_L(A,bar(M),lambda)).
```

All matrix actions use binary products before addition. The quadratic form
is `sum_i (bar(x_i)*(sum_j(m_ij*x_j)))`; the determinant triple is
`(M12*M23)*M31`. No step assumes unrestricted associativity in O or beyond.

CPU mode calls `ck.cpu_multiply` in FP64 and needs neither CuPy nor a compiled
GPU library. GPU mode requires both a device and a loadable compiled library,
then calls `ck.multiply` on CuPy arrays. It never calls CPU multiplication.
Its report records the number of compiled calls and product vectors, GPU
model (no UUID), CUDA runtime/driver, ABI, and library hash.

In **both** modes the following calculations are on the host: seeded input
generation, conjugation sign changes, coordinate permutations, scalar
arithmetic, sums, real operator assembly, FP64 NumPy SVD/eigvalsh, and exact
SymPy polynomial/rank calculations. GPU FP32 means CK products have FP32
inputs/results; reductions and spectral calculations subsequently use host
FP64. This is a hybrid experiment, not a GPU eigensolver or speed benchmark.
Input matrices are generated in host FP64 identically across backends, then
cast at product dispatch. Stored `input_sha256` values identify the shared
scientific inputs independently of measurement precision.

## Tolerances and exact certificates

The numerical threshold is `64*epsilon*size*max(1,scale)`, where epsilon is
the **product precision's** epsilon. An operator rank uses its largest
singular value as scale and its real matrix order as size. Reports retain
the full singular spectrum, threshold, smallest retained value and largest
discarded value so borderline rank decisions can be reviewed. Equality
checks retain residual, scale and tolerance. A zero residual is not hiddenness:
the base operator must also have zero nullity.

Cubic eigenvalue checks retain raw `chi(lambda)` and the evaluation scale
`max(1,sum_k |c_k| |lambda|^(3-k))`; their ratio is compared with the stated
threshold. This accounts for cancellation in a vanishing polynomial. The
separate printed coefficient identity is evaluated without that normalization.

Operators with exactly integral entries of magnitude below 2^20 also receive
exact SymPy ranks where a rank is requested. Integer conversion is allowed
only after an equality-to-truncation check; measurements are never rounded
to manufacture an exact result. In this suite, such operators come from small
integer coefficients times basis vectors, where FP32/FP64 arithmetic represents
the relevant integers exactly. These are exact host certificates for the
recorded operators, not certificates for irrational examples.

For each higher-order Hermitian action A, the exact real characteristic
polynomial factors as `P^4`. Every irreducible factor exponent must be
divisible by four; otherwise the case fails. P and P_t are stored with
descending coefficients. `gcd(P,P_t)` records shared multiplicity.
The squarefree part of `P_t/gcd(P_t,P^n)` removes **all** roots shared with P;
its degree is the number of distinct hidden real values, since these
Hermitian spectral polynomials have only real roots. The resulting polynomial
is saved. Counts of distinct values are separate from eigenvalue multiplicity.
Positivity booleans are numerical, using eigenvalue thresholds; a value near
zero requires inspection rather than a claim of positive definiteness.

## Finite scans and failure interpretation

Default `samples=4` means four block trials per base dimension, four cubic
trials, and four generic higher-order trials per order. Each higher order
also has one trial for each of real, complex, and embedded-example controls.
Entries are uniform integers in [-2,2], Hermitian diagonals in [-3,3].
Each case has a stable PCG64 stream from `SeedSequence([seed,case_index])`;
the canonical indices are the case-table order above. Changing cases does
not change their inputs. Changing the set of orders or dimensions changes
stream consumption, so compare the saved matrices and input hashes when
pairing scans. These ensemble choices do not represent a uniform measure
on all matrices or prove generic behavior.

The circle grid uses theta=2*pi*k/points, k=0,...,points-1. Its angular step
is recorded; points must be a multiple of eight so printed anchors are
included. A finer grid can resolve features near those anchors but cannot
exclude eigenvalues between points or outside the circle. Numerical zeros
are rank-threshold decisions, not exact statements about trigonometric
values. No infinite-dimensional or operator truncation is used. Algebra
dimension, matrix order, coefficient support and circle spacing are explicit
finite restrictions, not convergence parameters for a general theorem.

A `passed` report means the **listed checks** passed. In particular the
Section 5 exclusion controls reproduce the paper's counterexamples to
similarity/conjugation closure; they do not assert those closure properties.
The `nonreal` circle exploration and generic higher-order counts do not
have an asserted universal outcome. A new discrepancy must be documented
as a discrepancy with the exact printed equation, preserving the original
formula and report. A passing future discrepancy regression would reproduce
the correction or counterexample, not confirm the disputed printed claim.

Reports checkpoint after each case and preserve earlier completed cases
when another fails. An exception or interruption inside a case can leave
that case without internal measurements; the failure record identifies it.
Raw exception messages are excluded to avoid local paths. Terminal output
alone is insufficient evidence for ranks, polynomial counts or provenance.
