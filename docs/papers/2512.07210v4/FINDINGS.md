# Findings: 2512.07210v4

**Completed review of six returned reports, 10 December 2026.**

The tested Clifford identities and coordinate-plane classification agree with
the paper. Theorem 8's proposed extra sedenion automorphisms fail ordinary
multiplication preservation under its stated vector action. The full real
derivation space has dimension **14** in dimensions 8, 16 and 32. The proposed
49-vector independent list has dimension **42**, with seven exact dependencies.
These are separate conclusions: a closed algebra of linear rotations need not
be an algebra of derivations of the sedenion product.

[Summary and reviewed PDF](2512.07210v4.md) | [Experiments](EXPERIMENTS.md) |
[Reproduction](README.md) | [Public evidence and checksums](results/README.md)

## Reports, completeness and provenance

All six original report checksums, scientific case digests, source manifests
and measured source snapshots verified. Every requested case was saved and
all declared checks completed. There were **94 passing checks**, including
intentional counterexample and dependency regressions. No failed or incomplete
run was supplied. The scientific review used saved machine-readable data;
the terminal pass messages were corroborating evidence only. Original local
reports and source snapshots were preserved unchanged.

| Public extract | Seed / samples per candidate | Cases | Checks | CK product vectors | Compiled GPU calls |
| --- | --- | --- | --- | --- | --- |
| [CPU FP64](results/reviewed-v2/cpu-f64.json) | 251207210 / 8 | All five | 24 | 77,120 | 0 |
| [GPU FP64](results/reviewed-v2/gpu-f64.json) | 251207210 / 8 | All five | 24 | 77,120 | 433 |
| [GPU FP32](results/reviewed-v2/gpu-f32.json) | 251207210 / 8 | All five | 24 | 77,120 | 433 |
| [Wider CPU FP64](results/reviewed-v2/cpu-scan.json) | 251207211 / 64 | Candidates, discrete | 10 | 78,336 | 0 |
| [Wider GPU FP64](results/reviewed-v2/gpu-scan.json) | 251207211 / 64 | Candidates, discrete | 10 | 78,336 | 432 |
| [CPU dimension 32](results/reviewed-v2/cpu-d32.json) | Deterministic | Derivations | 2 | 28,672 | 0 |

The complete scientific case payloads are identical between the default CPU
and GPU FP64 reports, and separately between the two wider FP64 reports.
This includes stored random inputs, outputs, witnesses, residuals and decisions;
it does not compare unsaved intermediate device arrays. FP32 has the same
exact decisions and identical exact host calibration/plane payloads, with
quantized random inputs and distinct floating residuals. Input streams were
regenerated from their recorded PCG64 seeds and matched all stored inputs.

All runs used Python 3.14.3, NumPy 2.5.5, SymPy 1.14.0, CayleyKernel 0.3.0
and its Python CPU backend. GPU runs used an NVIDIA GeForce RTX 5070 Ti,
CuPy 14.2.0, CUDA runtime integer 12090, driver integer 13000 and kernel ABI 5.
Hardware identifies the arithmetic context, not a host or device UUID.
Timings are excluded: these were not controlled performance experiments.

The validation revision was `38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and
kernel revision `1344e4a95ea718171da8edf49e83e87011613adf`. Both trees were
dirty, so the recorded file and compiled-library hashes are essential alongside
those revisions. Numerical companion sources, shared helpers, kernel sources,
build metadata and compiled-library hashes match across all six reports.
The later scans and dimension-32 run additionally captured the then-existing
review helper; that analysis-only file was absent from the first three runs.
Both measured versions are preserved in the [source snapshots](results/README.md#measured-sources).
The current review helper and evidence tests were completed afterward.

The returned runs record the runner's reviewed PDF identity; none used
`--paper` to independently hash a PDF on the run machine. The local source PDF
was independently checked against the reviewed SHA-256 during preparation
and at final archival. The PDF is not a numerical input to the experiments.

## Agreement with specific printed constructions

**Theorem 1 and Eqs. (11)-(13), pp. 11-12.** Exact positive-signature
Clifford arithmetic verifies `((7I-Phi)/8)^2=-1`,
`(3I-Phi_O)^2=-16`, and `e_89ABCDEF*Phi_O=Phi_P`. Denominators were cleared
and integer residuals are exactly zero. This supports those displayed
polynomial identities, without certifying geometric comass or every
intermediate argument in the proof.

**Equation (21), p. 18.** The stated idempotent squares to itself. All 1,365
four-factor subsets were enumerated: exactly 840 produce that idempotent
and 525 produce different elements. The latter count does not independently
classify all 525 alternatives as other calibrations or ideals.

**Equation (9), Eq. (10), Table 3 and Lemma 1, pp. 10-11.** All 35 quaternion
line signs agree with the stated coordinate identification. This checks the
sign pattern of the numerator of Eq. (9), not its geometric normalization.
Independent enumeration finds exactly the 15 coordinate planes listed in
Table 3: eight have 28 type-X nonassociative triads and seven associative
triads; seven have 12 type-A, 12 type-C, four type-X and seven associative
triads. Their ordered-middle-associator count is `8*28+7*4=252`, as on p. 8.
This is exhaustive for coordinate planes, not for continuously rotated
subalgebras or every higher-level statement in Theorem 2.

## Theorem 8: full derivation space and direct counterexamples

Differentiating ordinary multiplication preservation gives
`D(x*y)=D(x)*y+x*D(y)`. Its full coefficient system was assembled for an
arbitrary real d-by-d matrix D, including every scalar input and output slot.
No skew-symmetry or octonion-preservation assumption was imposed.

| Real algebra dimension | Equations | Unknowns | Exact rank | Derivation dimension |
| --- | --- | --- | --- | --- |
| 8 | 512 | 64 | 50 | 14 |
| 16 | 4,096 | 256 | 242 | 14 |
| 32 | 32,768 | 1,024 | 1,010 | 14 |

Every integer null vector satisfies every exact equation. Its independent
rank and a separate modular elimination modulo 1,000,003 give matching lower
and upper rank bounds. Because the coefficients are integers, the resulting
rank is also the rank over the reals. The full matrices, modular pivots,
independent original row indices and equation hashes are retained. Product
replays of these matrices have zero residual in CPU and both GPU precisions
at dimensions 8 and 16, and CPU at dimension 32.

Among all 84 proposed generators from the first two sign variations of
Tables 12-13, exactly the 21 O1 generators satisfy the Leibniz equation.
Their span has dimension 14, so they span the entire dimension-16 derivation
space. All 63 O2/P1/P2 generators fail; their exact pi/2 signed-permutation
maps also fail multiplication preservation. All runs agree on these decisions.
The paper's term "rank 49" is interpreted here as a proposed number of
independent generators, consistent with its use of 14 for G2; it is distinct
from standard Lie-theoretic rank.

A short witness is Table 13's first generator,
`beta=(e12+e47-e8B-eDE)/2`. Under Clifford vector conjugation,
`D(v)=[beta,v]`, Eq. (10) identifies the action with sedenion coordinates.
Write e_i for the imaginary unit with hexadecimal index i. Then

```text
D(e1)=-e2,   D(e4)=-e7,   D(e5)=0,   e1*e4=e5,
D(e1*e4)=0,
D(e1)*e4 + e1*D(e4) = -2*e6.
```

For its exact pi/2 map T, the same input pair gives

```text
T(e1*e4)= e5,
T(e1)*T(e4)=-e5.
```

The discrepancy is exactly 2 in all three default precisions. Both full
witness vectors are saved. Reversing the global Clifford action convention
negates D and inverts T, which does not repair either failure. These are
counterexamples to ordinary fixed-product algebra automorphisms under the
specified vector action. They do not assert that the paper's distinct
calibration objects have no useful symmetries or isomorphisms.

## The 49-vector list and a different closed rotation algebra

The listed 49 bivectors have exact span dimension **42**, with seven
independent integer dependency relations. The faithful bivector-to-vector
rotation action preserves this linear dependence. All 84 generators span
the same 42-dimensional space.

A further **exact host deduction from the saved generators**, rather than a
new GPU experiment, verifies closure of this space. An independent 42-vector
subset was chosen from the printed list. All 861 pairwise commutators are
expressed in that basis with saved rational coefficients and zero integer
membership residuals. The lower seven-coordinate and upper eight-coordinate
projections each have dimension 21; every matrix is skew, fixes the scalar,
and has no mixed blocks. Since 21+21=42, the space is the direct sum of its
two projection algebras. The lower projection is the full so(7); no abstract
classification of the upper subalgebra of so(8) is needed here.

Thus the corrected finite statements are: **42-dimensional closed rotation
span, 14-dimensional ordinary derivation space**. Closure under commutators
alone does not supply the missing Leibniz property. The dimension-16 and
32 nullspace certificates also show that every derivation is a repeated
diagonal copy of an eight-dimensional octonion derivation. This is a deduction
about the complete measured linear systems; it is not a theorem for every
higher doubling.

## Printed order relation and a distinct real S3 subgroup

Page 26 prints `psi^2=1` and `epsilon*psi=psi^2*epsilon`. For invertible
epsilon these imply psi=1. This algebraic inconsistency with a nontrivial
order-three generator follows directly from the printed relations.

The separately defined real pair rotation at theta=2pi/3 preserves the
sedenion product, fixes 1 and ell, and satisfies

```text
psi^3=1,   psi^2!=1,   epsilon^2=1,
epsilon*psi=psi^2*epsilon.
```

These relations are a **separate correction**, not a passing test of the
printed Clifford-beta formula. An exact host certificate works in Q(sqrt(3)):
write `2*psi=A+B*sqrt(3)` with integer A,B. Rational and sqrt(3) coefficients
of all 256 basis-pair multiplication residuals vanish independently. The
cube and epsilon relation also have zero integer residuals. Because psi
fixes ell while epsilon negates it, epsilon is outside the order-three
subgroup; together these maps give a real S3 subgroup. This does not classify
the full global automorphism group.

The nine sampled angle/pi values are 0,1/12,1/6,1/4,1/3,1/2,2/3,3/4,1.
Only 0 and 2/3 pass; the wider CPU/GPU reports agree exactly. Algebraically,
for the pair e1,e2, multiplication preservation in this particular rotation
family requires `cos(theta)=cos(2theta)` and
`sin(theta)=-sin(2theta)`. Hence theta must be a multiple of 2pi/3 modulo
2pi. The exact order-three certificate supplies sufficiency for those three
maps. This deduction is specific to the defined pair-rotation family.

## Precision, finite evidence and unresolved questions

The two FP64 seeds supply 72 pairs per candidate, or 6,048 distinct pairs in
total. CPU/GPU replays are paired observations, not independent extra samples.
FP32 adds the quantized 672-pair replay of the first seed. Across all 84 maps,
all inputs, transformations, witnesses, outputs and declared tolerances were
retained and reviewed, including rejected maps.

| Diagnostic | Default FP64 | Wider FP64 | Default GPU FP32 |
| --- | --- | --- | --- |
| Largest random residual for an accepted map | 3.552714e-15 | 5.329071e-15 | 1.907349e-6 |
| Largest accepted residual / declared tolerance | 0.00139636 | 0.00107146 | 0.00118218 |
| Real order-three map product residual | 5.551116e-16 | 5.551116e-16 | 1.554363e-8 |

The rank conclusions use exact certificates. As secondary diagnostics, the
smallest retained singular values are about 2.82843 and 3.46410 at dimensions
8 and 16; the largest discarded values are at most 2.09e-15. FP32-based rank
thresholds are 0.0234375 and 0.324760, leaving a clear measured gap. The
host float64 reference contractions used in the review are numerical
cross-checks of saved floating outputs, not exact floating error certificates.

GPU execution applies to CK products. Clifford arithmetic, basis signs,
linear systems, nullspaces, modular ranks, SVD, transformations, random input
generation, reductions and relation compositions remain host-side. FP32
casts each CK product's operands, then assembles results in host float64.
These results therefore do not describe an entirely FP32 solver. Thresholds
are conservative diagnostics, not universal forward-error bounds.

No further runs are required for these findings. The review does not prove
a global classification of the ordinary automorphism group, enumerate all
calibration representations, establish geometric calibration properties,
classify Sharp/Harp ideals, validate the particle-physics speculation, or
resolve arbitrary higher-dimensional cases. More seeds would explore
numerical behavior, but cannot repair the displayed exact counterexamples.
Passing discrepancy regressions reproduce disagreement with a printed claim;
they **do not** mean that claim was confirmed.
