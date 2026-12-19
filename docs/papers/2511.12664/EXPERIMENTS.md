# Experiment guide

Source: the journal PDF identified in [2511.12664.md](2511.12664.md).
Executable code: [experiments.py](../../../tests/papers/arxiv_2511_12664/experiments.py)
and [runner](../../../tests/papers/arxiv_2511_12664/run.py).

## Claim mapping

| Case | Printed target | Experiment and interpretation |
| --- | --- | --- |
| `binding_shift` | Eqs. 1-4, pp. 3-4; Eqs. 10-16, p. 6; Eqs. 17-19, pp. 6-7 | Compare composed diagonal action with bipolar elementwise binding; self-unbind; positive-exponent Fourier shift against positive cyclic roll; retain opposite-shift residual; explicitly construct ancilla interference probabilities from `(x+y)/2` and `(x-y)/2`; include negative overlap. Passing identities support these finite mappings. |
| `lcu` | Eqs. 6-8, p. 4; Eq. 9 and Fig. 1, p. 5 | Apply actual ancilla preparation, controlled `U_k=diag(v_k) H^tensorN`, and inverse preparation to the all-zero state. Compare the good branch with the mean, retaining its success coefficient. Iterate `Q=-A S0 A^dagger Sgood` through r=0..12 by default and compare probabilities with the rotation law; retain conditional fidelity and signed overlap. Random K=9 and K=3, identical, zero-sum and orthogonal controls. The zero-sum and p0=1/2 cases are discrepancy regressions against an unconditional near-unit-success claim. |
| `analogy` | Eqs. 20-22, pp. 8-9; Table 1 interpretation | For new seeded nine-vector codebooks compare `Dollar*(V_USA*V_Mexico)` with all nine distributed terms. Save codebooks, all nine cosine scores, Peso's rank and strict-win flag, and the uniform-LCU initial success probability. Correct expansion is a check; winning every random draw is not required. This is an extension, not an exact replay of the authors' unknown seed. |
| `rms` | RMS and phase-map bullets, p. 11; cosine equivalence language, p. 6 | Execute the printed exponential formula, preserve orthogonal and antipodal witnesses, compare with the derived periodic kernel for Gaussian vectors, test positive rescaling and explicit zero-domain rejection. A passing collapse regression contradicts preservation; it does not validate it. |
| `classification` | Hybrid feature/prototype construction, pp. 10-11; Fig. 3 dimension scan | Controlled synthetic 4x4 binary patterns, one-pass unnormalized bundling, identical input split for each D. Compare cosine, normalized-amplitude overlap (control), printed RMS overlap and host-sampled Hadamard counts. Save test labels, scores, predicted classes, weighted F1 and shot errors. Finite dimensionality and codebook sensitivity are exploratory measurements, with no required F1 threshold or peak location. |
| `printed_table` | Table 1 and its caption, p. 9; shot analysis, p. 8; Eq. 19 | Recompute similarities and their standard errors directly from the six count pairs. Compare the D=16 classical column, include 0.00005 rounding uncertainty and a conservative six-SE discrepancy flag. Record Peso/Mexico margin and its independent-run SE. Evaluate r=6 with printed initial amplitude 0.11; distinguish initial alpha-squared from final probability 0.98. This is a deterministic audit, not fresh quantum evidence. |

## Conventions and controls

All CK calls represent complex numbers as `(real, imaginary)` real coefficient
pairs. CPU calls use `ck.cpu_multiply`; GPU calls use CuPy buffers and
`ck.multiply`, requiring both a CUDA device and the compiled library.
All multiplicative experiment paths through `Engine.mul` use this adapter.
Independent NumPy formulas serve as scientific references. GPU mode has no
CPU multiplication fallback.

Input generation, exponentials, norms, sums, ancilla mixing, Walsh matrices,
FFT, reflections, scalar statistics and binomial sampling are on the host,
mostly in float64/complex128. GPU `float32` quantizes the CK operands and
products only; it is not an entirely float32 quantum simulator. GPU transfers
occur at each product batch. These runs measure numerical consistency,
not acceleration. `printed_table` is predominantly host accounting and
contains a small CK signed-overlap control.

The QFT convention is explicitly positive exponent: `sqrt(D)*ifft`, followed
by the printed positive linear phase and `fft/sqrt(D)`. Vectors are indexed
from zero. Binding is pointwise complex multiplication; no nonassociative
products or reassociation assumptions are introduced. Quantum states and
bundles receive L2 normalization where specified, never per-component
binarization. Raw bundled classical sums preserve all nine analogy weights.

Non-power-of-two D is excluded to avoid an unspecified qubit-padding
convention. D=16,32,64,128,256 are the complete default scan. Actual LCU
state simulations are restricted to the requested D<=32 (larger D is omitted
only for that case, explicitly recorded in expected counts). This is a
finite-resource cutoff, not truncation of an infinite series. Ancilla size is
`2^ceil(log2(K))`. A Householder matrix prepares amplitudes `1/sqrt(K)` on
exactly the active K labels; inactive labels have zero weight and identity
SELECT blocks. Using Hadamards over all ancilla labels with arbitrary
padded operators would define a different bundle. S0 reflects only the
full ancilla/system all-zero state, as described below Eq. 8; this is the
ordinary state-amplification realization of the printed formula, regardless
of the paper's use of the word 'oblivious'.

The default 8 trials include random K=9, random K=3, identical K=3/K=2,
zero-sum K=2 and orthogonal K=2 cases. All amplification rounds are kept,
including overshoot. The cap is 12 by default and no monotonicity is assumed.
A zero good branch has no conditional state. Fidelity is insensitive to the
sign acquired when the rotation crosses zero; the report retains the real
signed overlap so that controlled-preparation effects remain visible.

Residual tolerance is `128*eps(dtype)*sqrt(size)*max(1,max(abs(reference)))`.
For LCU round r, size is `(r+1)^2 * ancilla_dimension * D`; otherwise it is
the stated vector size (or one for table arithmetic). Every checked residual
and actual tolerance is saved. Large tolerances and observed residuals must
both be considered when interpreting FP32 agreement. Integer-input binding
and nine-term expansion admit exact independent algebraic reasoning, but
this implementation records floating measurements rather than claiming
an exact arithmetic backend. Zero-vector domain checks are explicit.

The classification patterns are exactly the two 16-bit arrays in the source.
Labels alternate 0/1, independently flipped pixels have probability 0.1,
first 100 images train and last 50 test. Two independent random bipolar level
vectors are cyclically shifted by pixel index 0..15 and added. Each class
prototype is the sum of its 50 training encodings; there is no retraining.
Ties use NumPy argmax (class 0). Zero sample or prototype norms yield an
explicit `undefined_zero_vector` record, never a silently repaired vector.
The data RNG depends only on seed and trial, so image/label hashes match
across D. Level codebooks are independent across D and are saved. Across
CPU/GPU modes, seed, D and trial fix identical inputs and input hashes.

Shot counts are synthetic binomial draws using `P0=(1+similarity)/2`.
The report records their count, not an assertion of hardware execution.
For similarity s, the sampling SE is `sqrt((1-s^2)/shots)`, twice the SE of
P0. Classification uncertainty and model-selection uncertainty are distinct.
Small floating CPU/GPU differences can alter a synthetic binomial draw or a
near-tie prediction. Compare continuous scores and input hashes before
interpreting sampled F1 differences.

## What passing means

The harness checks mathematical identities, explicit domain behavior and
reproduction of identified discrepancies. It does not require random
classification accuracy or analogy success. Machine-readable `passed`
therefore describes the intended regression, not the truth of every printed
claim. No test addresses quantum advantage, device fidelity, asymptotic
resource optimality or the authors' precise MNIST splits.
