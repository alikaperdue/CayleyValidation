# Experiment guide: 2611.20105v1

Read the [paper summary](2611.20105v1.md) for source identity and conventions.
The executable implementation is
[experiments.py](../../../tests/papers/arxiv_2611_20105/experiments.py), with
[report runner](../../../tests/papers/arxiv_2611_20105/run.py) and
[CPU checks](../../../tests/papers/arxiv_2611_20105/test_experiments.py).

## Cases and falsifiable questions

| Report case | Paper location | Measurement and interpretation |
| --- | --- | --- |
| `ordinary.LL` | Thms. 5.2, 5.7, pp. 14-16 | All `d^2` basis products; integral target coordinates and equality of integer spans with `L` |
| `ordinary.LP` | Thms. 5.2, 5.8, pp. 14,16-17 | Same, with target `P=L'`; factor order is retained |
| `ordinary.PL` | Thm. 5.2; Rem. 5.9, pp. 14,17-19 | Containment in `P`, equality/strictness, exact index, missing target witness |
| `ordinary.PP` | Thm. 5.2; Rems. 5.3,5.9 | Containment in `L/2`, equality at `n=2`, strictness at `n=3,4`, exact index |
| `balanced` | Thms. 4.5-4.6, pp. 12-13 | Both formal coefficient lattices of `M dot M` compared with `L,P` |
| `prime_closure` | Cor. 5.10, p. 19 | `P dot P` compared with `P`; first nonintegral-coordinate witness when nonclosed |
| `reverse_into_L` | Rem. 5.12, p. 20 | Equality at `n=3`, failure of containment at `n=4`; scan larger levels |
| `right_bridge_P_to_L`, `right_bridge_L_to_P` | Prop. 5.11, pp. 19-20 | Exact image lattices for `x*u` and `(x*u)/2`, `u=1+e_(d/2)` |
| `left_bridge_P_to_L_extension` | Companion extension of Prop. 5.11 | Compare `u*P` with `L`; no expected agreement asserted |
| `sampled_products` | Companion numerical stress cases | Four ordered lattice pair types, independent coefficients in `[-3,3]`, `samples^2` products each |
| Generator transcription test | Def. 3.1, Prop. 3.8/3.10, pp. 6,9 | Recurrence independently compared with tensor-entry supports and powers of 2 |

For each requested `n`, `d=2^n`. The default levels are `1,2,3,4,5`, including
dimension 32 beyond the matrices displayed in the paper. Level 6 extends to
64 dimensions. No basic algebra or kernel tests are included.

## Controls and expectations

At `n=1`, the runner expects closure of `L,M` to fail (Remark 4.1, p. 10),
and records explicit rational witnesses. The paper's `z=(1+i)/2` has
`z*z=i/2`; its `y=1/2` in `P` has `y*y=1/4`. At `n=2` all four product
inclusions are expected to be equalities (Remark 5.3). At `n=3,4` the two
strict inclusions are expected to be proper (Remark 5.9), and prime closure
is expected to fail. The octonion/sedenion distinction in Remark 5.12 is a
separate control. A passed nonclosure or discrepancy check reproduces a
counterexample; it is not evidence for the failed closure assertion.

For `n>=5`, strictness, prime closure, reverse containment in `L`, and the
left bridge are measurements without imposed answers. The universal printed
closure/generation claims still have explicit expectations. A failed expectation
makes the report fail without suppressing its measurements.

## Exact arithmetic, scales and witnesses

Bases stored under `bases` represent `2H` and `2H'`; each integer product is
four times the corresponding product of actual lattice vectors. Thus targets
for `LL,LP,PL,PP` are respectively `2*(2H),2*(2H'),2*(2H'),2H`.
The bridge `u` is stored as `2u`. Its second image `(x*u)/2` uses scale 8,
so the target is `4*(2H')`. All other bridge and closure relations use scale 4.

Membership is computed as `products * target.inverse()` over the rationals.
Nonintegral coordinates disprove inclusion. A canonical **column** Hermite
normal form of the transposed generator matrix identifies the exact integer
span. Reports store its columns as rows of the serialized matrix, under the
explicit `hnf_columns_scaled` key: the matrix's columns are the basis vectors.
The paper displays lower triangular row forms, so printed matrices must be
compared as lattices, not by raw matrix equality with these column forms.
The runner checks the lattice assertions associated with Remark 5.9; it does
not claim a separate transcription audit of every displayed matrix entry.

For included spans, the determinant ratio gives `[target:product_span]`;
index 1 means equality. Nonintegral product coordinates and missing target
vectors are retained as exact strings with no rounding. Ordinary product row
`i*d+j` identifies the zero-based generator pair `(i,j)`. The serialized bases
and witnesses make counterexamples reproducible even for exploratory cases.
All CPU lattice decisions have tolerance zero. Integer arithmetic extends
CK's trusted `twist(i,j)` and XOR output index bilinearly; there is no
independent sign convention or multiplication oracle being tested.

The balanced decomposition uses formal `sqrt(2)` coefficients. It makes no
irrational rounding assumption. Both exact coefficient lattices are recorded.
All expressions are binary `x*y`; `x*u/2` means `(x*u)/2`. No nested product
is reassociated, and left and right multiplication are separate experiments.

## GPU execution and host work

GPU mode requires CuPy, a visible CUDA device, and CK's compiled library.
It fails when any prerequisite is missing and never falls back to CPU
multiplication. It calls compiled `CK.multiply` on contiguous batches of
scaled integer lattice vectors for every ordered generator pair, bridge,
and sampled Cartesian pair. It synchronizes by copying results to the host.

**Host work remains substantial:** lattice construction, random coefficients,
exact reference products using trusted CK basis signs, all membership and HNF
calculations, determinants, balanced formal-component assembly, and residual
calculations. A GPU report contains the same exact host lattice evidence plus
floating device replay evidence. A successful exact lattice decision alone
does not demonstrate a successful GPU replay. `compiled_gpu_calls` and
`gpu_replays` must be nonzero and complete.

For each batch, measure `max(abs(device_product-exact_reference))` in the
scaled integer coordinates, before any rounding. Tolerance is
`32*eps(dtype)*dimension*max(1,max(abs(reference)))`. Reports retain the
residual, reference scale, dimension, tolerance and pass/fail. Divide a scaled
residual by 4 for the ordinary unscaled product (8 for the divided bridge).
The tolerance is a conservative diagnostic threshold, not a theorem about
forward error. Both FP64 and FP32 runs are needed to expose precision effects.
These dyadic, bounded inputs may be exactly representable; that does not
establish numerical stability for arbitrary large or irrational inputs.

There is no spatial discretization or series truncation. The only finite
cutoffs are the chosen levels and sampled coefficients. Exhaustive basis
products decide each finite lattice relation for all integer coefficients
under exact bilinearity; sampled cases stress the numerical replay and do
not add an all-level proof. Larger levels increase exact normal-form cost
sharply. Seed scans affect sampled products only.

## Reports and completed review

[Reproduction commands and return files](README.md) describe the report schema.
Reports checkpoint after each completed level. `state=failed` and `failures`
are evidence to return, not reasons to discard a run. Sanitized error types
omit raw exceptions and stack traces because these may expose local paths.
An interrupted run may have `state=running`; return it too. A hard process kill
can preserve only the last completed checkpoint.

The [completed findings](FINDINGS.md) and [public evidence](results/README.md)
record the four-run review: checksums, parameters, source identities, exact CPU
recomputation through level 6, CPU/GPU agreement, and replay counts/residuals.
The CPU-only [review module](../../../tests/papers/arxiv_2611_20105/review.py)
reproduces the audit and produces allowlisted extracts in a fresh directory.
Original local reports remain unchanged. Smith normal forms of the saved
product-basis coordinates additionally determine the finite quotient groups.
