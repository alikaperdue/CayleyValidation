# Experiment specification: 0512517v1

Read the [summary](0512517v1.md) for definitions and printed ambiguities,
and the [run guide](REPRODUCE.md) for commands. Every run records all selected
dimensions, seeds, samples, product precision and tolerances.

## Cases and decisions

| Runner case | Printed source | Measurements and controls | Meaning |
| --- | --- | --- | --- |
| `block_schur` | Theorem 2.3 and Corollary 2.4, pages 8-9; Schur discussion and Theorem 2.6, 10-11 | Full `L_(a,b)^2` against `[[A,-S],[S,A]]`; `C=A+S A^-1 S`; `F=I+(A^-1 S)^2`; SVD singularity of `C,F,L_(a,b)`; corrected and printed log determinants | Block and singularity agreement test paper claims. A passing printed-prefactor discrepancy regression reproduces a correction. The fixed `a=e1,b=2e2` control avoids a vacuous singular determinant comparison. Random pure integer inputs extend beyond that control. |
| `spectrum_orbits` | Theorem 3.1, 12-13; example, 14-15; Theorem 3.5 and Corollary 3.6, 18-19; orbit statements, 3, 9, 15, 20; Corollary 4.5 proof, 22 | QR restriction of `M=-L_a^2` to `H_a` perpendicular; full eigenvalues, clusters, quartet Gram/membership residuals; distance to 1; modular rank of `L_raw^2+||raw||^2 I`; rotation squared-operator equality; reflection similarity and kernel projector difference; both signs of derived `sqrt(mu)` lift; nullity of printed proof's `(a,-ell)` | A missing unit value is recorded as a failed scientific check, not silently repaired. An integer rank bound of `d-4` implies at most four unit-square directions; `H_a` already supplies four, leaving none in its perpendicular space. This addresses the normalized doubly pure scope of Corollary 3.6, not every nonpure element. |
| `constructions` | Proposition 4.3, 21; Corollary 4.5, 22-23 | Unit doubly pure `a`, QR-generated unit `b` in `H_a` perpendicular; explicit products `(a,b)*(tilde(a),tilde(b))` and `(a,+/-tilde(a))*(b,-/+tilde(b))`; rotated guaranteed pairs and frame/nullity checks | Tests the actual printed explicit constructions and finite existential witnesses. A symplectic-coordinate endpoint uses a separate guaranteed pair. No claim to survey all pure alpha or all possible beta. |
| `printed_spectral_lift` | Spectrum definition/example, 13-15; Proposition 3.3, 16-17; Theorem 4.4 and example, 22-23 | Fixed unit `a=(e1+e10)/sqrt(2)`; restricted squared eigenvalues; complete SVD and attempted proof witness for `(a,2e8)`, literal expanded `a+2e16`, and the derived `(a,sqrt(2)e8)` | Three distinct inputs. Printed variants are discrepancy regressions requiring nonsingularity; the derived variant requires singularity and explicit annihilation. Passes must never be summarized as confirmation of the printed example. Runs once, irrespective of dimension/sample scans. |
| `stiefel` | Definitions and Theorem 5.2, 24; question, 25; related discussion, 26 | Exact integer equal-norm pure orthogonal pairs from a Householder numerator; full SVD of `L_(a,b)`; modular determinant; explicit annihilation after lifting `((a,b),hat(a,b))`; unequal-norm control | A nonzero determinant modulo 65521 is an exact nonsingularity certificate for an integer Stiefel pair, hence a counterexample to the page-25 universal question at that dimension. A zero residue alone establishes nothing about real singularity. The frame lift remains independently testable. |

## Input families and scope

For `spectrum_orbits`, sample zero at `d>=16` embeds the paper's sparse
`e1+e10` example. Other samples use doubly pure integer coefficients in
`[-2,2]`, normalized on the host. An additional unnormalized operator is
built for exact rank certificates. The `d=8` samples control the restricted
spectral and construction machinery in the paper's smallest stated scope.

For `stiefel`, choose an integer pure vector `v`, let `N=v dot v`, and use

```text
a = N*e1 - 2*v*v[1]
b = N*e2 - 2*v*v[2].
```

The matrix `N*I-2*v*v^T` has transpose times itself `N^2 I`, so the two
columns are orthogonal and have equal squared norm `N^2`. This is a
structured finite family, not a uniform sample of a Stiefel manifold.
Reports retain `v,N,a,b`. Their multiplication operators have exactly
integral entries in the allowed range, including in the GPU FP32 replay.

All random streams are `NumPy PCG64(SeedSequence([seed,case_index]))`;
case indices are fixed in `CASES`. Dimensions and then samples consume the
stream in the supplied order. Compare runs with identical ordered dimensions
and sample counts. Adding dimensions before an existing dimension changes
its inputs. The per-case host-input digest is computed before precision
conversion, so matching CPU/GPU inputs can be checked independently of
dtype. Derived eigenvectors may differ across numerical backends even with
identical input hashes.

## Arithmetic, tolerances and exact evidence

CPU mode uses `CayleyKernel.cpu_multiply`, which produces FP64 coefficients
without a device. GPU mode requires CuPy, a visible device and the compiled
CayleyKernel library, and uses only `CayleyKernel.multiply` for algebra
products. Missing prerequisites are errors with saved reports. There is no
CPU multiplication fallback in GPU mode.

Input generation, normalization, tilde/swap, QR, matrix assembly, matrix
composition, reductions, SVD, eigenproblems, solves, logarithmic determinants
and modular elimination run on the host. The GPU experiment measures
compiled algebra products and the mathematical operators they build; it is
not an end-to-end GPU eigensolver or performance benchmark. Counts of
compiled calls and products are retained. Each product result is brought
back to host FP64 for linear algebra.

Residual checks use maximum absolute error and
`32*eps(product_dtype)*size*max(1,operand_max_abs)`. The usual size is the
largest array dimension. Scalar log-determinant checks instead use
`d*max(cond(A),cond(C),cond(F))` because determinant evaluation amplifies
matrix error. Reports include the resulting scale and tolerance. A large
conditioning allowance limits what a log-determinant agreement establishes.

Numerical rank uses
`8*eps(product_dtype)*max(matrix_shape)*max(1,sigma_max)`.
Full singular spectra, the smallest retained singular value and largest
discarded value are saved. Values near this threshold require precision
comparison; they are not exact rank proofs. Eigenvalue clusters use the
residual tolerance above and expose multiplicities and within-cluster spread.
Repeated nearby eigenvalues can merge numerically. Near-zero squared values
are not substituted into reciprocal quartet formulas: the largest positive
eigenvalue supplies that quartet and the sampled spectral lift.

Exact modular elimination is used only when every measured entry is exactly
integral and has magnitude below `2^24`; it never rounds measured entries to
integers. Integer products in elimination are bounded by the square of
65521 and fit int64. A nonzero modular determinant certifies a nonzero
integer determinant. Modular rank is a lower bound on real rank, so the
reported real-nullity upper bound is exact for that measured integral
matrix. A zero modular determinant is inconclusive. Entries from a single
integer-vector times a basis vector have no nontrivial summation, making
the certificate's integral scope explicit under the trusted product model.

These experiments allocate complete multiplication operators. The default
base dimensions are 8,16,32; lifts reach dimension 128 in the Stiefel case.
The optional base dimension 64 reaches 256. No infinite-series cutoff,
mesh discretization, omitted coordinates, or large-level sparse surrogate
is used. The limitations are finite dimensions, finite structured samples
and finite precision. Numerical scans do not prove universal spectral
multiplicities or manifold identifications.

## Failure interpretation

`checks` contains both ordinary claim comparisons and explicitly named
discrepancy regressions. Any false check is retained as a
`scientific_check` failure and gives a nonzero runner exit status after the
remaining cases finish. An execution exception is a separate `execution`
failure; missing prerequisites or a wrong supplied PDF give a `setup`
failure. Exception type is retained, while exception messages and tracebacks
are omitted to avoid exposing local paths.

The Findings file must distinguish falsification of a printed universal
claim, a gap in a particular proof, and numerical ambiguity. In particular,
failure of `(a,-ell)` does not alone refute Corollary 4.5's existential
conclusion. Reflection kernel differences do not refute spectral equality.
