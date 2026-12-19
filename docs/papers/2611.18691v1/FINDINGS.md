# Findings: reviewed CPU and GPU evidence

The five returned machine-readable reports complete this review. All seven
cases finished in each run and all controls passed. That is **not** agreement
with every printed claim: several cases deliberately preserve discrepancies.
The strongest additional arithmetic result is an explicit failure of the
printed Kloosterman bound (46), with an exact finite residue certificate.
No further device runs are needed for the conclusions below.

## Evidence, completeness, and provenance

The [public evidence index](results/README.md) links five sanitized extracts,
[checksums](results/reviewed-2026-11-22/SHA256SUMS), original report hashes, and
exact character certificates. Full parameters, per-case measurements,
residuals, scales, tolerances, and source identities are retained. Terminal
messages alone were not used to establish numerical agreement.

| Run | Seed; samples; periods | Passed controls | Largest control residual |
| --- | --- | --- | --- |
| [CPU float64](results/reviewed-2026-11-22/cpu-f64-s261118691.json) | 261118691; 8; 2,3,4,5,8,9,16,25,32,64 | 892 | 8.39e-14 |
| [GPU float64](results/reviewed-2026-11-22/gpu-f64-s261118691.json) | Same primary parameters | 892 | 8.39e-14 |
| [GPU float32 products](results/reviewed-2026-11-22/gpu-f32-s261118691.json) | Same primary parameters | 874 | 2.89e-6 |
| [CPU size/seed scan](results/reviewed-2026-11-22/cpu-scan-s261118692.json) | 261118692; 16; 32,64,128,256 | 1674 | 1.04e-12 |
| [GPU size/seed scan](results/reviewed-2026-11-22/gpu-scan-s261118692.json) | Same scan parameters | 1674 | 1.04e-12 |

All five original SHA-256 manifests verify, and all five reports have identical
recorded source and binary hash manifests. The seven recorded validation
source files match the reviewed checkout, including the corrected serializer.
The kernel revision is `1344e4a95ea718171da8edf49e83e87011613adf`;
validation HEAD is `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` with tracked
changes, so the file hashes, rather than HEAD alone, identify the execution.
Kernel Python source hashes were also checked against the local checkout.
Recorded native/Rust binary hashes agree across runs; those device binaries
were not independently rebuilt or re-executed during this evidence review.
All reports verify the supplied PDF against the hash in the [summary](2611.18691v1.md).

Reported execution versions are Python 3.12.3, NumPy 2.4.6, CayleyKernel 0.3.0,
with the Rust CPU backend. GPU reports identify an NVIDIA GeForce RTX 5070 Ti,
CuPy 14.2.0, ABI 5, runtime code 13020 and driver code 13000. GPU quaternion
products actually require the compiled kernel; Fourier matrices, reductions,
SVD, rank, and other analysis are performed on the host as documented in the
[guide](EXPERIMENTS.md). These runs do not demonstrate GPU acceleration of the
entire analysis.

Both float64 CPU/GPU pairs have **identical saved measurement trees**. This
includes shared host calculations and is not an independent GPU verification
of every host quantity. Float32 products show small rounding differences and
coarser pole exclusions; they do not reverse the qualitative discrepancies.
The original earlier serializer failure is supported by the supplied terminal
trace, but no separate original failed report is available in the returned
five-directory set. It is not counted as a successful scientific run or as
additional numerical evidence. The five completed reports use the fixed code.

## Clifford representation and division assumptions

For the displayed matrices (13), all 16 relations (14) hold, as do the gamma5
square, anticommutation, and printed volume matrix in (15). The measured real
rank of the 16 ordered Clifford monomials is 16 in every run. These support
the concrete quaternion matrix representation.

They do not support Theorem 4.1's chain of algebra isomorphisms. Analytically,
H tensor C and Cl_2(C) have real dimension 8, M_2(H) has dimension 16, and
M_4(C) and the complexification of Cl_(1,3)(R) have dimension 32. Compatible
identifications are H tensor C ≅ M_2(C), Cl_(1,3)(R) ≅ M_2(H), and
Cl_(1,3)(R) tensor C ≅ M_4(C). The state module must be distinguished from
its coefficient algebra.

The nonzero factors `1+iI` and `1-iI`, with **central** i, multiply to zero
(residual exactly 0 in every run). This is a counterexample to the division
assumption for biquaternions used in Theorem 4.4. It does not test or dispute
CayleyKernel or the norm property of real H. H tensor C was not substituted
with octonions.

## Stencils, factorization, and probability

The three-point and five-point derivative matrices are both exactly
skew-adjoint in these finite periodic examples, while their largest entry
difference is 1/6. Thus skew-adjointness alone does not uniquely select the
three-point stencil. This is a counterexample to that step of the argument,
not a construction satisfying every hypothesis of Theorem 4.4 simultaneously.

Under the ordinary positive Hilbert adjoint, Eq. (23) disagrees with the
sampled Eq. (19) operator: the float64 maximum-entry residual ranges from
0.05847 to 1.62521 in the primary set, and 0.02175 to 1.73107 in the scan.
The separately labeled **mass-sign partner** factorization passes its
controls. It is the corrected algebraic operation in these examples, not
confirmation of the printed L†L identity. Abstractly, a positive-semidefinite
L†L cannot equal an unrestricted Lorentzian wave symbol of indefinite sign.
A different notion of adjoint would require an explicit definition.

For `i(psi[t+1]-psi[t-1])/2=E psi[t]`, sampled E>1 produces an amplification
root outside the unit circle. Even at E=0.5, where both roots have modulus
one, initial values psi[0]=psi[1]=1 give squared norms `1,1,2,1,1,2,...`.
Skew-adjointness of the difference alone therefore does not guarantee
conservation of the one-slice probability for arbitrary two-branch initial
data. A selected branch or another conserved form could impose additional
structure. Availability of slices {0,1,2} verifies the stencil timing used in
Theorem 5.1; these calculations do not establish matter creation or an
algebra-generating cosmological algorithm.

## Sieve: exact deletion, surviving branches, and spatial tails

The finite projectors satisfy S†=S, S²=S, and the stated Fourier action;
the massless chiral symbol anticommutes with gamma5. For tested even Q>2,
the exact Nyquist index is removed, agreeing with the restricted statement
(38). At Q=2 it survives: `gcd(1,2)=1`, contradicting Theorem 5.2's blanket
claim for all even Q≥2. The zero mode p=0 is removed for every tested Q>1;
p=1 is a proxy for small momentum, not an exact zero mode.

For dyadic Q≥8 the retained modes p=1 and p=Q/2−1 have equal small sine
symbols. The scan observes:

| Q | Magnitude near 0 | Magnitude near pi | Maximum projector tail beyond distance 1 | Maximum projected derivative tail |
| --- | --- | --- | --- | --- |
| 32 | 0.1950903220 | 0.1950903220 | 0.5 | 0.25 |
| 64 | 0.0980171403 | 0.0980171403 | 0.5 | 0.25 |
| 128 | 0.0490676743 | 0.0490676743 | 0.5 | 0.25 |
| 256 | 0.0245412285 | 0.0245412285 | 0.5 | 0.25 |

There is an analytic explanation beyond the finite table: for Q=2^r the
coprime modes are exactly odd, so `S=(I-T^(Q/2))/2`. The constant 0.5 coupling
at cyclic distance Q/2 and derivative couplings of magnitude 0.25 near that
opposite point persist as Q grows. The retained branch near pi approaches
zero with the same `sin(2pi/Q)` scale as the branch near zero. Exact edge
removal therefore does not establish the single-species conclusion of
Corollary 6.4 for this dyadic family, and this projected position-space
operator does not have a fixed finite interaction radius.

This does not compute a full 3+1-dimensional species count or prove failure
of every possible reformulation of locality. It exposes missing steps in the
specific argument. Additional finite observations are that coprime ranges
need not be closed under products (p=1 squared is excluded for dyadic Q),
and that a Nyquist sequence excluded at Q>2 has reduced denominator 2, where
it survives. Deletion within one fixed period does not prove absence from a
union of rational periods.

## Propagator: restricted inverse, temporal symbol, and poles

The off-shell mode inverse in (41) agrees with the stationary 1+1 symbol
used in Section 7: float64 inverse residuals are at most 3.56e-15. Complete
coincident sums obey the sampled nonnegative-frequency bound (42). However,
the inverse acts as **S**, not the full identity, on the unsieved space.
Equation (40) therefore needs a projected delta or an explicitly restricted
space. The saved full-delta residual is nonzero.

Primary float64 reports have 59/60 complete coincident sums; float32 has
55/60. Incomplete sums have null full coincident norms and bounds, not a
claimed finite result obtained by silently deleting poles. The scan has
24/24 complete sampled off-shell sums. Float32 changes pole masks in four
primary rows, at zero mass and
(Q,omega)=(25,0),(25,0.2),(32,0.2),(64,0); whole-row norm differences
across those masks are not product-accuracy comparisons.

At finite Q=8, p=1, mass=0.3 and
`omega=sqrt(sin(2pi/8)^2+0.3^2)`, the matrix is analytically singular. The
smallest singular value is 4.63e-17 in float64 and 1.97e-8 in float32. Its
floating denominator of about −2.78e-17 is cancellation around an exact pole.
Detuning omega by delta gives inverse norm approximately `1/delta`, reaching
1e6 at delta=1e-6 in both scan reports. Finiteness at fixed Q away from poles
is supported; unconditional invertibility or uniform bounds as detuning
vanishes are not.

Section 7 also uses omega where Eq. (21) requires sin(omega) in lattice
units. At theta=0.7, their operator difference is 0.0557823; multiplying the
fully discrete operator by the Section 7 inverse gives residual 0.557823.
The continuum-time approximation and the exact temporal symbol cannot be
interchanged silently. None of these tests supplies the missing interacting
vertices or proves that renormalization is unnecessary.

## Character sums: counterexamples to the printed bound

The direct Kloosterman sums (45), evaluated through trusted quaternion phase
products, pass independent complex-exponential controls. Equation (46), as
printed with `2^omega(Q) sqrt(Q gcd(a,b,Q))`, fails in the following saved
cases (the gcd is 1 in all three):

| Q; a,b | Float64 K(a,b;Q) | Printed magnitude bound | Excess |
| --- | --- | --- | --- |
| 64; 43,19 | 18.8140096387 | 16 | 2.8140096387 |
| 128; 117,69 | 28.2214804591 | 22.6274169980 | 5.5940634612 |
| 256; 95,183 | −44.7650187511 | 32 | 12.7650187511 |

CPU and GPU float64 agree exactly in the saved measurements. The primary
float32 result is 18.8140125275, still above 16 by 2.81401, far beyond its
recorded character tolerance 0.0192.

This is also an exact, independently checkable counterexample at Q=64.
The [integer residue certificates](results/reviewed-2026-11-22/character-certificates.json)
show that `43x+19x^(-1) mod 64` takes residues 2,14,50,62 eight times each over
the 32 units. Hence

```text
K(43,19;64) = 16(cos(pi/16)+cos(7pi/16))
            = 16(cos(pi/16)+sin(pi/16)) > 16.
```

The strict inequality follows from `(cos x+sin x)^2=1+sin(2x)>1` for
x=pi/16. This exact identity checks
arithmetic inputs directly; it does not rely on a GPU tolerance to infer a
bound violation. The other two certificates likewise give finite exact
root-of-unity expressions.

A universally valid elementary replacement is the triangle bound
`|K(a,b;Q)| <= phi(Q)`, since there are phi(Q) terms of modulus one. This is
a weaker bound, not a claim to have repaired or proved an optimal general
Weil estimate. The observed failures invalidate the printed unrestricted
formula; they do not make finite sums divergent. The paper's proposed
reduction of every interacting loop to these sums remains untested because
an executable interaction prescription is not supplied.

## Beat density and root branch conventions

For z=u†v in the central complex scalar subspace, expansion of (48) gives
`2 Re(z exp(+2i omega t))`, equivalently
`2 Re(conj(z) exp(-2i omega t))`. The printed (49) uses z with the negative
exponent. Primary float64 direct-density discrepancies are 1.73090–11.38284;
the corrected expression agrees within 7.11e-15. The second seed widens the
printed range to 0.14951–14.39702 while the corrected maximum remains
7.11e-15. Float32 corrected residuals reach 2.87e-6, within their scaled
tolerances. A passing corrected-formula regression confirms that correction,
not agreement with the printed sign.

Generic sampled amplitudes need not be energy eigenstates. The separate
orthogonal positive/negative rest-state control has overlap zero and constant
density 2. Thus the possible frequency 2omega does not force a nonzero
density oscillation. The discrete rest mass sin(omega)=0.2902846773 also
differs from the linear approximation omega=0.2945243113. These tests neither
measure vacuum coupling nor derive an observed electron mass.

For Eq. (56), both lifted and principal roots square to the alternating
sequence, but differ by as much as 2 on the sampled indices. The statement
requires a lifted branch, rather than a pointwise principal root. Sampled
w and w+1 sequences agree within 1.92e-15; retaining lift metadata alone
does not change the original centered-difference sine symbol.

## Limits and optional future work

These are finite calculations at fixed spacing, not a continuum or interacting
field-theory construction. Dyadic locality and the Q=64 character example
also admit the explicit analytic deductions above. The stencil-clock
argument does not define a physical matter-generation algorithm. The
faithful 8×8 complexified left-action matrices used for norms are not claimed
to be minimal spinor modules. Conditioning-dependent tolerances and float32
pole exclusions limit near-shell comparisons.

Optional future work would specify the full generative dynamics, an
interacting action with vertices, a topology/spacing limit, and a precise
species-count prescription. Those definitions are required before broader
physical conclusions can be tested. No additional routine scan is required
to complete the present findings.
