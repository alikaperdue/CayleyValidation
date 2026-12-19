# Findings: 2609.11588v4

**Reviewed 11 December 2026. All eight returned protocol-2 CPU/GPU report sets
are complete: 4,036 passing measurement records and no reported exceptions.**
Within the finite scope below, the experiments agree with the printed
recursion, octonion leaf, and operation-count schedules. No counterexample
to a printed algebraic formula was found, and no corrected formula is proposed.
The rounding experiments give explicit witnesses with about **54.6%
product-relative error** despite passing the norm-scaled tolerance. This
supports the paper's warning about accuracy near zero divisors.

[Paper summary and PDF identity](2609.11588v4.md) |
[Experiment definitions](EXPERIMENTS.md) | [Reproduction](REPRODUCE.md) |
[Current public evidence](results/campaign-20261210/README.md) |
[Historical findings](FINDINGS-HISTORICAL.md)

## Report integrity and exact scope

The conclusions use the saved `report.json` and `measurements.jsonl` files,
whose original SHA-256 manifests were verified. The returned terminal summaries
corroborate completion but are not the source of scientific measurements.
All expected experiment identities, parameters, precision fields, completion
flags, residuals, tolerances, and absence of failures were checked. Each CPU
run has 461 records; each GPU run has 548. All five groups completed.

The campaign uses seed **260911588**, three samples per family, numerical
levels 1-8 (**N=2-256**), and exact binary-input references through level 5
(**N=2-32**), in float64, complex128, float32, and complex64. Each dtype has
87 numerical fixtures, four host QL variants per fixture, and one device
product per fixture. Exact references cover 51 fixtures per dtype. There are
348 device comparisons in total. Replayed host work and repeated fixed
controls are not independent additional samples.

All eight reports share Python 3.14.3, NumPy 2.5.5, CayleyKernel 0.3.0, and
the Python CPU backend. They identify validation HEAD
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and kernel HEAD
`1344e4a95ea718171da8edf49e83e87011613adf`. All **21 recorded source hashes**
match the measured implementation and are preserved as public source
snapshots. Working source hashes, rather than HEAD alone, identify the code.
The later protocol-2 auditor has its own source snapshot and digest.

Device reports consistently identify an NVIDIA GeForce RTX 5070 Ti, CuPy
14.2.0, runtime version code **12090**, driver version code **13000**, ABI 5,
and compiled-library SHA-256
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`.
The local loaded-library bytes also match that digest; no build-to-source
attestation or new GPU experiment is implied by this file check.

CPU/GPU parameters, source/version provenance, and every host measurement
match after excluding timings. For every dtype, all four host variants and
the recorded uploaded-device readback have the same canonical input SHA-256
for each of 87 fixtures. The auditor independently regenerated all 348
fixture fingerprints from the recorded generator, seed, precision, and
parameters. This verifies reported input pairing; it is not independent
attestation of the device's internal execution.

Original raw reports remain unchanged under the ignored
`validation-output/2609.11588v4/stage1-20261210-01/` tree. The
[public extracts](results/campaign-20261210/measurements.json) retain
scientific measurements, relevant provenance, input fingerprints, and original
report-file checksums. Timings, timestamps, terminal transcripts, personal
paths, environment variables, and unrelated workspace metadata are excluded.
[Public checksums](results/campaign-20261210/SHA256SUMS) cover the extracts,
source snapshots, auditor, and evidence guide. Historical evidence is separate
and unchanged; its measurements are not pooled into the current campaign.

## Agreement with printed claims

- **Theorem A.1, (A.1)-(A.2), pp.32-34:** the literal ordinary-transpose leaf
  agrees exactly with the trusted alternating product on all 196 ordered
  pairs of the 14 real coefficient-plane basis directions in complex
  imaginary octonions. These bounded dyadic checks have no rounding slack.
- **Theorem A.2, (A.4)-(A.5), Table 7, pp.34-37:** iterated printed recurrences
  agree with their closed forms through level 10; all ten table rows agree
  exactly. Executed semantic real multiplication-site counts agree through
  level 8. A/E/T comparisons concern the printed optimized schedule's
  recurrences, not instrumentation of the NumPy implementation's additions
  and halvings. Corollary A.4's direct/CC comparisons and small-N exceptions
  also agree. No CC numerical implementation or timing comparison was run.
- **(3.7), Algorithm 3.5, and Lemma A.7, pp.8-11,38:** twelve dense
  dimension-32 pairs cover the four declared real parameter lists, positive
  roots, negative roots, mixed weights, and transported leaves. All agree
  exactly with the diagonal-transport reference using trusted CK products.
  Applying the same inductive diagonal change beyond the first three levels
  is the companion's deduction, rather than a separately printed lemma.
- **Theorem 1.1 and the Section 3 coefficient-algebra construction:** sixty
  exact pairs cover moduli 3, 5, 15, and 17 at dimensions 2-32, including
  split coefficient algebras and a composite base ring. Agreement is evidence
  for these instances, not a proof over all rings or finite-field extensions.
- **Proposition 3.6 and Sections 5.1/5.5:** every sampled full output of the
  four QL variants satisfies the declared norm-scaled tolerance through
  N=256. References are exact rational products of the quantized inputs
  through N=32, then rounded trusted CK CPU products. FP32 extends the paper's
  binary64 protocol. The printed zero-divisor pair also evaluates to exact
  zero in the dimension-16 control; the current campaign does not supply an
  exact-reference N=512 reproduction of the paper's perturbation study.

The deliberately incorrect **Hermitian-transpose negative control** has maximum
discrepancy 2. Its passing regression detects that convention error; it is
not agreement with a Hermitian formula and is not a counterexample to the
paper's ordinary-transpose formula. No disputed formula was silently repaired.
No new test of CayleyKernel or the basic tower identities is claimed.

## Rounding evidence and explicit accuracy witnesses

The following maxima use 204 exact-reference host measurements per dtype
(51 fixtures times four QL variants) and 51 exact-reference device products.
Eta uses each output's unit roundoff. FP32 and FP64 diagnostics refer to
differently quantized inputs and perturbations, not identical exact operands.

| Dtype | Maximum QL eta | Maximum device eta | Largest near-zero QL relative error | Maximum device-vs-QL residual / tolerance |
| --- | ---: | ---: | ---: | ---: |
| float64 | 4.012731 | 3.004435 | 0.545759 | 0.000976563 |
| complex128 | 2.657394 | 2.289461 | 0.537831 | 0.003906250 |
| float32 | 2.691964 | 2.487455 | 0.545759 | 0.000976563 |
| complex64 | 2.933851 | 2.181757 | 0.537831 | 0.003906249 |

Source: [recomputable summary](results/campaign-20261210/summary.json),
derived from [all scientific records](results/campaign-20261210/measurements.json).
Norms and eta are floating diagnostics; coordinate errors below the exact
cutoff were formed by exact rational subtraction before conversion to norms.

A real binary64 witness has seed 260911588, dimension 16, sample 1,
family `near_zero_divisor`, octonion leaf enabled, and sequential accumulation.
Its ordered-input SHA-256 is
`f5fc2591bae4cabf4f88a8a19b7c825e1ad38895bf65c72fea17a42f4a776820`.
Its exact product norm is `9.506280048170602e-16`, QL error norm is
`5.188138751496279e-16`, relative error is `0.5457590903283656`, and eta is
`2.336529974798507`. Its infinity error is `3.2230715863096663e-16`, below
tolerance `9.094947017729284e-13`. With the level-two-only leaf the same
fixture has relative error `0.2783201340570651`; blocked accumulation does
not change either relative error. The trusted binary64 CPU reference's
relative error is `1.178794790792206e-16` on this fixture.

The complex128 dimension-16, sample-1 witness has relative error
`0.537830589337147` with the octonion leaf versus `0.22707140697206665` with
the level-two leaf. [witnesses.json](results/campaign-20261210/witnesses.json)
retains exact hexadecimal input coordinates, input digests, all four
recorded host variants, and device metrics for one witness in each dtype.
CPU reconstruction checks reproduce the published host error metrics from
those inputs. These are numerical accuracy examples, not algebraic
counterexamples or evidence of a universal leaf-accuracy ranking.

The smaller multiplication count can therefore coexist with worse relative
accuracy on particular inputs. This is consistent with the identity
`relative_error = unit_roundoff * eta * ||x|| * ||y|| / ||xy||` in Section 5.5:
a small exact product norm magnifies a small absolute error.

## Blocked accumulation helps some samples and worsens others

For real binary64 exact-reference inputs, blocked accumulation reduces the
maximum eta from 3.929602 to 1.927787 with the level-two leaf and from
4.012731 to 2.336530 with the octonion leaf. However, a reduced maximum does
not mean every fixture improves. Comparing error 2-norms on the **same**
51 exact-reference fixtures with the octonion leaf gives:

| Dtype | Blocked lower error | Equal error | Blocked higher error |
| --- | ---: | ---: | ---: |
| float64 | 6 | 41 | 4 |
| complex128 | 10 | 38 | 3 |
| float32 | 12 | 36 | 3 |
| complex64 | 12 | 31 | 8 |

These pairwise counts are in the summary's `accumulation_comparisons`.
For complex64 with the octonion leaf the maximum eta increases from
2.882398 to 2.933851. Together with the near-zero witnesses, these observations
show that this blocked summation order is neither a universal improvement
nor a remedy for product-relative inaccuracy. They extend the finite rounding
investigation without contradicting the paper's specific archived results.

The observed real maximum eta of 4.012731 does not refute the paper's reported
maximum 3.70: that was an empirical result for fastCD's own schedule and input
archive, not a universal bound. The companion has different code, summation
orders, and fixture distributions. Its sample size and exact cutoff cannot
establish the suggested average `sqrt(log N)` growth or reproduce the paper's
full stability study.

## Device interpretation and remaining mathematical questions

All 348 device-vs-host QL comparisons pass, along with the separately checked
recorded device-vs-CPU and exact-reference device errors. Maximum absolute
device-vs-QL residuals are `3.3306690738754696e-16`,
`2.797157557069881e-16`, `2.384185791015625e-7`, and
`1.463816801106077e-7` for float64, complex128, float32, and complex64.
The device executes trusted CK.multiply. **All paper QL schedules, fixtures,
controls, references, and metrics run on the host.** These reports provide
numerical agreement with device products; they do not implement or benchmark
GPU QL, reproduce fastCD's optimized C timings, or establish speedups.

The numerical tolerance is the stated real `128*N*epsilon*||x||*||y||` or
complex `64*N*epsilon*||x||*||y||`. It is an acceptance rule, not a proved
worst-case bound. All outputs are compared, with no series truncation or
spatial discretization. The level cutoff changes the tested finite algebra;
the exact cutoff changes the oracle from rational accumulation to a rounded
reference. Larger-level agreement cannot supply missing exact error metrics.

The optional second-seed/N=1024 and exact-reference/N=512 scans were not
returned. They remain optional future work and are not needed for these
finite conclusions; no further run is requested. The experiments do not
settle arbitrary inputs, parameter lists, all rings, characteristic two,
rank optimality, reducing the logarithmic factor, worst-case stability,
linear resident-memory usage, fastCD timing tables, or application gains.
Original reports, historical evidence, and unrelated workspace work were
preserved. No commit or push has been made.
