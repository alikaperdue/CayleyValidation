# Experiment design for 2609.11588v4

Status: current protocol-2 campaign reviewed and complete, 11 December 2026.
See [findings](FINDINGS.md), [reviewed evidence](results/campaign-20261210/README.md),
and [reproduction commands](REPRODUCE.md).
The [historical campaign](FINDINGS-HISTORICAL.md) remains separate.
See the [paper summary](2609.11588v4.md) for source identity and the
[run guide](REPRODUCE.md) for complete commands.

## Cases and falsifiable targets

| Report case | Printed source | Scope and decision rule |
| --- | --- | --- |
| `A1_leaf_all_real_basis_planes` | (A.1)-(A.2), Theorem A.1, pp.32-34 | All 196 ordered pairs of the 14 real directions of complex imaginary octonions. Compare the literal four-map formula with `(CK(X,Y)-CK(Y,X))/2`. Require exact equality. |
| `A1_transpose_negative_control` | Ordinary transpose qualification, p.33 | Deliberately substitute a Hermitian transpose. Require a nonzero discrepancy so that the test detects this convention mistake. This is a hypothesis/control check, not a printed-claim counterexample. |
| `A2_recurrences_vs_closed_forms` | (A.4)-(A.5), pp.34-35 | Compare independently iterated printed recurrences with closed forms through at least level 10. Exact integer equality. |
| `A2_table7` | Table 7, p.37 | Separate literal targets for all ten QL M/A/T rows; exact integer equality. |
| `A2_executed_M` | Theorem A.2, p.34 | Count input-dependent real multiplication sites on the executed recursion, excluding known-zero unit coordinates, through `--max-level`. Require equality with M; no claim of instrumenting optimized A/E. |
| `A4_schedule_comparisons` | Proposition A.3 and Corollary A.4, pp.36-37 | Compare direct and CC formula counts with QL counts, including small-N exceptions and the comparison excluding CC scalings. No CC numerical implementation or hardware timing claim. |
| `3_parameter_branches_A7_transport` | (2.3), (3.7), Algorithm 3.5, Lemma A.7, pp.4,8-11,38 | Dimension 32, four fixed parameter lists, `samples` dense integer pairs per list. Exercise positive-root two-real-call, negative-root one-call, mixed signs and weights, and transported octonion leaves. Compare with a diagonal transport of CK's standard product; exact bounded dyadic equality. |
| `3_odd_ring_one_call` | Theorem 1.1, Section 3, Corollary 4.4, pp.3,7-11,17-19 | Exact moduli 3,5,15,17; all levels 1-5; `samples` pairs each. Use S=(Z/mZ)[i]/(i^2+1) and the level-two base case. Compare with integer accumulation using CK signs, reduced modulo m. Includes split coefficient algebras and a base ring with zero divisors. |
| `3_dense_full_output` | (2.6), (3.7), Proposition 3.6, pp.6,8-11 | All output coordinates, all requested dimensions beyond the exact-reference cutoff; compare four QL variants with CK CPU binary64. Finite norm-scaled tolerance, not an exact rounding reference. |
| `5_printed_zero_divisor_control` | Section 5.5 example, p.30 | Exact Gaussian-Fraction evaluation of the printed `(e1+e10)*(e4-e15)=0` at dimension 16. Control for the error investigation; the suite does not survey basic zero-divisor structure. |
| `5_rounding_exact` | Sections 5.1 and 5.5, pp.23,28-30 | All output coordinates through `--exact-level`, four fixture families, four QL variants. Exact rational products of the actual quantized binary inputs, from CK signs. Record eta, absolute and product-relative error for QL and CK CPU; apply the norm-scaled tolerance. |
| `6_gpu_vs_paper_ql` | Proposition 3.6; accelerator question, Section 6, p.31 | Device CK.multiply vs host paper QL on the same fixture stream, plus residual vs host CK and exact-reference metrics where available. This investigates portability, not a GPU implementation of QL. No fallback. |

The four parameter lists, in level order, are
`[-1,-1,-1,-1,-1]`, `[1,1,1,1,1]`, `[-4,1,4,-1,4]`, and
`[4,-4,-1,4,-4]`. All transformed coordinates remain small dyadics in these
fixtures. The leaf basis check also has only small dyadic intermediates
(far below 2^53), so binary64 operations there are exact. This exactness
argument does not extend to the Gaussian rounding experiments.

## Arithmetic and parenthesization

Imaginary vectors retain an explicit zero e0 coordinate. Every product in
this experiment multiplies two operands; no associativity is assumed and no
unparenthesized chain of algebra multiplications is used. The only ordinary
three-vector product is `cross3`, whose coordinates are pairwise scalar
products and differences. In (A.2) the maps use ordinary transposes and
central i. Complex pairing is bilinear. Full multiplication is reconstructed
in the order specified by (2.6).

`method.py` implements (A.3) through three real evaluations of the entire
nonrecursive map, and the leaf through three real cross products for each of
four complex cross products. The M counter counts semantic input-dependent
real multiplication sites for one pair; NumPy fixed-map matrix operations,
known zeros, signs, and copies are outside it. It is not a hardware instruction
counter. This implementation has not been optimized to use exactly 156 leaf
additions or 15 leaf halvings. A/E/T tests compare the **printed schedule's
recurrences and table**, not this implementation's instruction counts.

The default real root uses Corollary 3.4 only on real inputs. Complex inputs
enter the two-call kernel directly. In the parameter experiments positive
parameters keep the recursion over R until a negative parameter requires C.
The reference diagonal change multiplies the upper block by sqrt(-mu) at
each level, computes the standard product with CK, then divides by the same
coordinate factors. The complex CPU reference uses four trusted real products
combined by complex bilinearity; it does not conjugate coefficients.

The modular implementation uses pairs of Python integers, multiplication via
three base-ring products, and the modular inverse of 2. It uses the fixed
coefficient algebra even when i^2+1 splits. The projections read the two
coordinates; they do not require that S be a field. Modulus 15 extends the
field examples to a composite residue ring within Theorem 1.1. An even
modulus is rejected: this illustrates the hypothesis, without claiming that
all possible characteristic-two algorithms are impossible.

## Rounding investigation and controls

For each dimension and sample the runner generates Gaussian, correlated,
sign-cancellation, and (N >= 16) near-zero-divisor pairs. Gaussian operands
are normalized, correlated pairs perturb one operand by epsilon, and the
cancellation family changes alternate coordinate signs. Near-zero-divisor
fixtures embed the printed pair and add dense random perturbations of size
`epsilon/2` in the chosen real precision. The perturbation is not a guarantee
of any specific resulting product norm; the report records that norm.

For each fixture run both the level-two-only and octonion-leaf schedules,
with sequential and blocked accumulation. Blocked accumulation groups eight
coordinatewise pairing contributions, then combines blocks by a balanced
tree. The pairing difference in B is accumulated from coordinatewise signed
differences. These summation orders, sparse map matrix operations, and input
families can differ from fastCD. Timings are single Python/NumPy observations
or synchronized device calls, exclude fixture/reference work, and are
exploratory measurements with no performance acceptance threshold. They
cannot reproduce the paper's optimized C timings or confidence intervals.

The exact oracle converts each **actual binary input** to Fractions, evaluates
every output with trusted CK signs and exact real/imaginary rational arithmetic,
then subtracts the computed coordinate exactly before converting the error
to a floating metric. Norms and eta are floating diagnostics. No reference
is produced by the QL formula under investigation. `relative_error=null`
means the exact product norm is zero; `eta=null` means an operand norm is zero.
Each exact metric also records the epsilon and unit roundoff used.

The default numerical tolerance is the paper's real `128*N*epsilon*||x||*||y||`
or complex `64*N*epsilon*||x||*||y||`. FP32 uses the same expression with
FP32 epsilon as an **extension** of the protocol; the paper's stated numerical
claim concerns binary64. The CK CPU reference always computes in binary64
(or four such real calls for complex inputs); its own eta uses binary64
roundoff, separately from the tested QL precision. Input and output dtypes
are reported. A pass means the stated finite acceptance bound holds. It does
not imply accurate product-relative results near a zero divisor, a worst-case
bound, or the paper's reported eta maxima/average growth.

## Cutoffs, provenance, and untested questions

There is no series truncation or spatial discretization. Dimension is the
algebra level, not an approximation to a fixed infinite product. Products
always compare **all** output coordinates. The cutoff `--exact-level` changes
the oracle from exact rational accumulation to rounded CK CPU, while
`--max-level` limits sampled algebras. Default levels 1-8 mean N=2 through
256, and exact levels 1-5 mean N=2 through 32. Fixed leaf, count, ring, and
parameter cases have the separate scopes in the table; raising max-level does
not enlarge their parameter/ring sample dimensions. All ten count-table rows
are checked even when the numeric max-level is smaller.

CPU and GPU mode regenerate identical inputs when seed, samples, dtype, and
cutoffs match. GPU mode repeats the host controls and numerical schedules,
and adds CK device products. Every numerical record includes an ordered-input
SHA-256 over little-endian dtype, shape, and coefficient bytes. The device
record also hashes a host readback of the uploaded operands, outside timing,
and aborts that group if the fingerprints differ. **All QL work, references, modular experiments,
fixture generation, and metrics remain on the host.** Only CK.multiply runs
on the device. The runner requires CuPy, a visible device, and the loaded
compiled library before running cases. Device calls synchronize and never
silently execute on the CPU.

Reports identify the PDF digest, parameters, seeds, package versions, checkout
HEADs, relevant source content hashes, CPU backend, optional native binary
hash, and GPU model/runtime/driver/ABI/library digest. HEAD alone cannot
identify an uncommitted implementation; content hashes are authoritative.
They omit absolute paths, environment variables, host/user names, Git remotes,
and raw tracebacks. A source-stability check detects relevant source changes
during the run. Do not edit the implementation while running the suite.

Not settled here: all commutative rings, arbitrary finite-field extensions,
all parameter lists, field-rank optimality, a characteristic-two replacement,
a universal error bound, native-C timing reproduction, resident memory peaks,
or a fully device-resident QL implementation. The linear-storage conclusion
in the paper is a geometric depth-first allocation argument, not an observed
memory result here. Additional low-dimensional leaves and reducing the log
factor remain mathematical questions. Do not infer any resolution from count
extrapolation or a finite numerical pass.
