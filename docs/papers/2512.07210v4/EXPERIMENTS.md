# Experiment specification: 2512.07210v4

**Reviewed against six complete CPU/GPU reports; see [Findings](FINDINGS.md).**
[Summary](2512.07210v4.md) | [Run commands](README.md) |
[Findings](FINDINGS.md) | [Executable experiments](../../../tests/papers/arxiv_2512_07210v4/experiments.py)

| Case | Printed source | Computation | Scope and interpretation |
| --- | --- | --- | --- |
| `calibrations` | Eqs. (8)-(14), Theorem 1, pp. 8-13; Eq. (21), p. 18 | Exact Cl(15,0) sparse products for psi squared, Phi_O identity, Phi_P identity and idempotency; all 1,365 four-factor subsets; identify the 35 signs in Eq. (9) using Eq. (10) | Tests the printed polynomial equalities and 840/525 count; does not establish calibration comass or classify ideals |
| `planes` | Eq. (6), p. 8; Table 1, p. 5; Table 3 and Lemma 1, p. 11 | Enumerate all binary three-dimensional spans among the 15 labels; classify every unordered triple by three parenthesized associators | Exhausts the 15 coordinate planes, not arbitrary continuously rotated subalgebras; compares exactly with the printed eight O and seven P4 planes and 252 count |
| `derivations` | Eq. (15), p. 15; Tables 7,12-13, pp. 20,32; Theorem 8, p. 27 | Every coefficient of every basis-pair Leibniz equation for arbitrary real d-by-d D; exact integer nullspace, modular rank, independent null-vector rank and product replay | Exact finite linear-system certificate for the entire ordinary derivation space at d=8,16; tests the continuous-generator interpretation of the claimed 49-dimensional algebra |
| `candidates` | Sign variations, p. 19; Tables 12-13, p. 32; Theorem 8's listed basis, p. 27 | Both first variations of all 42 printed bivectors, 84 maps total; evaluate infinitesimal Leibniz, exact pi/2 map multiplicativity and seeded real pairs; exact ranks and seven dependency certificates for the listed 49 vectors | Direct counterexamples are stronger than rank alone; reports distinguish finite maps from infinitesimal generators |
| `discrete` | Eqs. (24)-(25), pp. 25-26; printed psi relations, p. 26 | Epsilon; a separately defined real order-three candidate; finite angle scan; generic-plane negative control | Checks individual maps and relations; does not equate the real candidate with the printed Clifford-beta expression or prove a global group classification |

## Coordinate and product conventions

Real arrays have dimension 8,16 or optionally 32, with scalar first. At dimension
16, zero-based imaginary indices 1,...,15 are the hexadecimal labels 1,...,F.
They map under Eq. (10) to generator masks in the same order; CK signed
one-based labels are requested with index+1. The 35 signs in Eq. (9) explicitly
check that identification. They are not an independent reference test of CK.

Linear matrices act on columns, with `D[k,i]` the k coordinate of D(e_i).
The Clifford vector action is `[beta,e_i]`, not sedenion conjugation by beta.
For each signed term `s*e_ij/2`, the matrix entries are `D[j,i]=-s` and
`D[i,j]=s`. The four terms have disjoint pairs. Their pi/2 map T fixes the
other eight coordinates (including the scalar); on each active pair it equals
D. This avoids trigonometric rounding for all finite candidate maps.
The 84 maps cover O1, O2, P1, P2; sign variations 3-4 and mixed domains are
outside Theorem 8's claimed group and are not included.

The three associator tests at a<b<c are `[b,a,c]`, `[a,b,c]`, `[a,c,b]`,
with `[x,y,z]=(x*y)*z-x*(y*z)`. Patterns nonzero/zero/zero, zero/nonzero/zero,
zero/zero/nonzero and all nonzero are A,B,C,X. All zero is the associative
quaternion triad. Report counts distinguish these categories and unexpected
patterns. The 15 coordinate spans are independently enumerated and compared
with the transcribed Table 3 labels; they are not counted merely by reading
that table.

For Clifford arithmetic each blade is a 15-bit mask; a blade product is XOR
with sign equal to the parity of the crossings of its ordered basis vectors.
Each vector squares to +1. Reports serialize blades as four-digit hexadecimal
**bit masks**, distinct from the paper's strings of vertex labels. All
coefficients are exact integers. Tests of psi and Psi_plus clear denominators
8 and 16 before multiplication. A four-factor comparison clears the common
factor 16. All 1,365 subsets, including nonmatching ones, are retained.

## Exact derivation certificate

Let `C[i,j,p]` be the trusted structure coefficients. The row for (i,j,k) is

```text
sum_p C[i,j,p]*D[k,p]
- sum_p C[p,j,k]*D[p,i]
- sum_p C[i,p,k]*D[p,j] = 0.
```

There are d^3 equations and d^2 unknowns, ordered lexicographically by (i,j,k)
and row-major matrix coordinates. Equations with scalar input are included.
No form of D is assumed. SymPy DomainMatrix computes an integer-scaled basis
of the rational nullspace. Every null vector is checked against every exact
row. The independent rank of those vectors is checked separately. A second
sparse elimination modulo prime 1,000,003 supplies a lower bound for the
rational matrix rank. The saved pivot columns and independent original row
indices allow the modular certificate to be reconstructed.

If the modular rank is r and there are n independent exact null vectors with
r+n=d^2, the rank over Q is exactly r. Because the equation coefficients are
integers, its real rank is the same. This combines a lower and upper bound;
it does not infer exact rank from a small floating singular value. Reports
save all nullspace matrices, exact verification decisions, the sparse-row
SHA-256 and the modular data. Rows can be regenerated from CK and their
reported ordering. Product replay checks the Leibniz equation for each saved
matrix using CPU products or compiled GPU products.

For d<=16 the report also saves every singular value of the equation matrix
computed with **host NumPy float64 SVD**. Its diagnostic threshold is
`64*eps(requested_dtype)*max(matrix_shape)*largest_singular_value`.
The exact certificate decides rank; this numerical diagnostic is secondary.
SVD is omitted at d=32 to avoid an unnecessary dense allocation.

## Finite maps and witnesses

The candidate report retains each printed four-term expression, D, T,
all-basis maximum residuals, the worst basis pair, and complete left and right
vectors at that pair. For the 49 vectors explicitly listed in Theorem 8,
reports preserve list order, exact span dimension and all independent integer
relations in that order. The scale of the Clifford commutator convention is
global, so it does not affect independence or the Leibniz test.

Random x,y use Gaussian samples stored after quantization to the requested
precision. All inputs, their SHA-256, T(x*y), T(x)*T(y), residuals and
tolerances are saved. A pass on an exhaustive bilinear basis test establishes
a real linear identity for that exact signed-permutation map; random tests
provide floating arithmetic stress, not additional mathematical exhaustiveness.
Random pairs for rejected maps are retained too, without requiring a random
sample to find a discrepancy already exhibited on the basis.

The separate order-three map fixes the scalar and ell coordinates and acts on
imaginary octonion coordinates, i=1,...,7, as

```text
T_theta(e_i)   = cos(theta)*e_i + sin(theta)*e_(i+8)
T_theta(e_i+8) = -sin(theta)*e_i + cos(theta)*e_(i+8).
```

It is evaluated at theta=2pi/3 for its relations, and at the user-selected
finite angles for a wider scan. The printed p. 26 psi-squared relation has its
own residual, rather than being changed to psi cubed in place. Epsilon is
`diag(I8,-I8)`. A pi/2 rotation of just coordinates 1 and 2, fixing everything
else, is a deliberately false automorphism control.

## Precision, tolerances and reporting

All exact Clifford, plane, integer nullspace, and signed-permutation basis
comparisons use zero tolerance. CPU products use float64. GPU products use
the requested float32 or float64, with operands explicitly cast for every CK
call. Integer basis/candidate coefficients are small enough to be exactly
represented in both. Host map application, sums and reductions use float64.
The float32 experiment is therefore hybrid arithmetic, not a wholly FP32
linear algebra implementation.

For irrational maps and their basis products the tolerance is
`64*eps(dtype)*16*max(1,maxabs(lhs),maxabs(rhs))`. Random candidate tolerances
are `128*eps(dtype)*16*max(1,maxabs(x)*maxabs(y))`, one recorded threshold per
candidate batch. Order-three composition uses `128*eps(dtype)*16`.
These are conservative diagnostic thresholds, not proved error bounds.
Full residuals and tolerance values are saved so reviewers can assess margins.

The default seed is 251207210 and samples=8 **per each of the 84 candidates**.
Each case has a separate `PCG64(SeedSequence([seed,canonical_case_index]))`;
case selection order does not change its random stream. Float64 CPU and GPU
reports with matching parameters should have identical stored random inputs.
Float32 inputs may differ because of quantization. Only `candidates` uses
random numbers; the remaining cases are deterministic.

Defaults are derivation dimensions 8 and 16 and angle/pi values
0,1/6,1/3,1/2,2/3,1. The optional dimension 32 applies only to `derivations`;
all paper-specific candidates and plane counts stay at dimension 16. These
are finite systems and finite parameter samples. There is no series cutoff,
mesh or time step, and no numerical differentiation or exponential truncation.

GPU mode requires CuPy, a visible device and compiled CK library. Missing
prerequisites fail the saved report; there is no host product fallback. The
calibration and plane cases stay entirely on the host. The derivation basis,
rank certificates and map construction also stay on the host; their product
replays and candidate/discrete CK products execute on the GPU. Reports count
compiled calls and vectors; GPU mode with no compiled calls fails. No
performance comparison is intended.

Checks named `discrepancy`, `counterexample`, `dependence` or `negative_control`
pass when a declared false identity is detected or an exact dependency is
reproduced. A runner status of `passed` **does not mean every printed claim
agrees with the measurements**. Interpret individual residuals and the
[findings status](FINDINGS.md).

## Review of returned evidence

The default CPU/GPU FP64 and GPU FP32 reports, paired second-seed FP64 scans,
and CPU dimension-32 extension have been reviewed. The scans cover 64 pairs
per candidate at seed 251207211 and nine angle values. These are completed
measurements, not additional runs required from a reviewer.

The [review helper](../../../tests/papers/arxiv_2512_07210v4/review.py) reads
reports without starting a GPU. It verifies checksums, scientific digests,
measured sources, exact nullspace and modular rank certificates, candidate
witnesses, seeded inputs, saved metrics and paired CPU/GPU measurements.
Host float64 tensor contractions provide a secondary numerical cross-check of
stored floating outputs; they are not exact floating error certificates.

Further exact host analysis uses the saved generators to verify all 861
commutators of an independent 42-vector subset. Rational membership
coefficients and their common basis labels are retained in review.json.
The exact separate order-three map is represented by integer A,B with
`2*psi=A+B*sqrt(3)`. Rational and sqrt(3) coefficients are checked separately
for multiplication and group relations. These are review deductions, not
new GPU measurements or a reinterpretation of the paper's printed beta.
