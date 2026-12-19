# Experiment guide

These experiments test finite consequences of the supplied manuscript and a
separate binding extension. `check=true` means an implementation control passed
or a measurement completed. It does **not** mean the printed scientific claim
is true. Printed-bound comparisons and retrieval accuracy have separate fields.
Discrepancy regressions preserve the printed expressions.

| Report case | Source and target | Method and controls |
| --- | --- | --- |
| `paths` | §5.1, p8: shortest-path count | Enumerate coordinate-flip orders for k=1,2,3,4,6; retain printed 2^k, enumerated count and corrected k!. Exact integers. |
| `binomial_tail` | §5.1, p8: tails below .476 and .47 for n=10000 | Sum binomial probabilities using log-gamma and FP64 compensated summation. Strict endpoints are k<=4759 and k<=4699. Record continuity-corrected normal approximation, printed bounds, residual and comparison. The symmetric upper tails follow from the same distribution. |
| `middle_shell` | §5.1, p8: half-space wording | Compute central binomial mass and the mass on each strict side. |
| `permutation_probability` | §6.4.2, p15 | Enumerate all sixteen 4-bit words for identity versus two transpositions; measure expected mismatch count and fraction. Keep the printed count-as-probability expression. This is a finite exact expectation, not an independence assumption across output coordinates. |
| `noise` | §5.1, pp8–9: d+e-2de | A and B differ in floor(n/4) fixed coordinates. Independently flip each A coordinate with probability e=1/3. Record both distances, misidentifications, mean residual against the realized d, and a Hoeffding bound with per-record alpha=1e-9. Noise is Bernoulli, not exactly floor(n/3) flips; no 17-standard-deviation interpretation is imposed. |
| `binding` | §6.4.1–2, pp14–15; §6.7, p18 | Bipolar componentwise binding preserves Hamming distance; odd-majority distributivity; coupled even-tie control; ordered-pair inverse formulas with explicit inverse permutation. Unchanged ties are a negative control. No universal claim that every product is dissimilar. |
| `record_retrieval` | §6.9, pp19–20; clean-up §6.1 p12 | Odd-majority bundles at loads 3,9,31. Unbind role zero and rank its value among max(64,load) random items. Record accuracy, ties and margin. Ties count as unsuccessful. No target accuracy is asserted. |
| `analogy_and_normalization` | §6.11 p20; §7.3 p26 | Preserve `(D*A)*B`. Raw bipolar sums reproduce the four-term p26 expansion exactly. Separately normalize the two records using independent random tie vectors and record cosine to peso. Separately construct the p20 three-field H,K with shared roles; report raw-sum and normalized involution residuals without silently replacing one by the other. |
| `inference` | §7.2, pp24–25 | Same six role vectors across training and query; independent people for each example and held-out query. Accumulate 1,4,16 rules as printed. Rank G(a,c) among all 27 combinations of three relations and ordered pairs of three query people, including reflexive pairs. Record accuracy and margin. Raw sums are used; these measurements do not also validate a normalized binary implementation. |
| `random_indexing` | §7.1, pp22–23 | Synthetic 16-word/128-document Poisson(.3) counts. Each document has 10 positive and 10 negative coordinates. Compare batch with streaming accumulation exactly and record relative Gram error after dividing by 20. No corpus or LSA performance claim. |
| `cd_binding_extension` | Extension of §5.3 p11 desiderata, not a paper claim | Dimensions 4,8,16,32,64 by default. Compare basis and unit-normalized dense bipolar roles. Measure distance distortion, conjugate-unbinding residual and a two-item clean-up margin; retain the largest inverse-residual witness. Products are trusted CK primitives. |

## Arithmetic and statistical interpretation

Bipolar vectors use -1/+1. Elementwise multiplication represents XOR only for
bipolar operands; multiplication of raw sums is an explicitly labeled algebraic
extension. Majority maps zero to the supplied random tie vector. Matrix dot
products for retrieval use the selected FP32/FP64 arithmetic; cosine diagnostics
are host FP64. HDC dimensions may be arbitrary integers >=32; there is no
truncation of a 10,000-bit vector to a power of two. CD dimensions must be powers
of two in [2,256]. Dense CD roles are divided by sqrt(n) in the selected dtype.

No spatial/time discretization, infinite series, or hidden cutoff is used.
Finite trials, finite dictionaries, limited CD dimensions and floating reduction
order are the material cutoffs. At load 31, a mean margin or accuracy from 32
trials has substantial sampling uncertainty. Report success counts and do not
interpret small CPU/GPU differences near ties as a mathematical contradiction.
FP32 CD diagnostic scale is 5e-5 and FP64 is 5e-12; these are interpretation
budgets for application residuals, not assertions that dense-role recovery must
succeed. The product is never reparenthesized to force recovery.

## Device boundary

CPU mode calls no GPU operation. GPU mode requires CuPy, a visible device and
compiled CayleyKernel; prerequisite failure is a failed report, never a skip or
CPU fallback. HDC vector operations use CuPy; CD products use `ck.multiply` with
CuPy operands. Host work in **both** modes includes PCG64 input generation,
permutation indices, combinatorial/binomial analysis, synthetic random indexing,
FP64 cosine diagnostics, ranking after device score transfer and JSON writing.
This is a scientific replay, not a fully device-resident benchmark. Device
model/runtime, library hash and ABI are recorded without UUIDs or hostnames.

## Not tested

Associative-memory dynamics, pointer-chain prediction, permutation loop quality,
the shared-relation inference failure examples on p25, large-corpus semantics,
complex HRR, and the neuroscientific proposals are not replicated. Random noise
is independent; correlated/adversarial errors require different analyses.
The CD extension does not establish arbitrary-role invertibility or replace
XOR in every cognitive construction.

In the CD two-item control, if both sampled values coincide, the first coordinate
of the second is flipped to keep the dictionary distinct and the distance ratio
defined. Largest-residual witnesses include the actual coefficients, bound
value and recovered value; they can be replayed without reconstructing RNG state.
