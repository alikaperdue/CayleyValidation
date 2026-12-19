# Experiment guide: 1912.01351v1

All default runs cover every row below. `diagnostic` records have no pass/fail
threshold; their measurements must be reviewed. Other records state both the
residual and tolerance. A complete run can contain a discrepancy against the
paper while its discrepancy regressions pass.

| Case | Paper location | Question and control | Saved measurements |
| --- | --- | --- | --- |
| `exact-witness` (CPU only) | Prop.4.9, Eq.(1), p.11 | Fraction coefficients via trusted CK.basis, kernel units (1,2,4); predicted printed disagreement vs proposed outer brackets | Exact rational inputs and both bracketings |
| `basis-claim-census` | Prop.4.9, pp.11-12 | Exhaust the stated function identity on 512 positive unit triples, including 1; historical discrepancy regression | All triples, printed residuals, agreement/disagreement counts; expected census 344/168 |
| `basis-proposed-brackets` | Extension to Eq.(1) | Evaluate G with changed outer brackets independently of printed F | Every observed and predicted vector |
| `dense-octonion` | Prop.4.9 and bracket extension | Seeded integer triples in [-3,3]^8; replace an all-zero vector by 1 | Inputs, printed defect, proposed identity residual, value scale |
| `dense-quaternion-control`, `associative-printed` | Prop.4.9 control | Restrict to coordinates 0..3 in a common quaternion subalgebra; compare both F and G | Same inputs/scales, separate control residual |
| `pole-cancellation` | Thm.4.14 proof, Eq.(2), p.14, cancellation p.16 | Predicted `F(t e4)-q(t e4)=2 t^-7 e4`; t=1/2,1/4,1/8,1/16 | Actual unscaled pole and normalized coefficient |
| `regularity-printed`, `regularity-corrected` | Def.4.1 p.7; Prop.4.11 p.12 | At z=1, lambda=e1, mu=e2; analytic Jacobian of `Bz/|z|^8`, B assembled from the stated transform | B, Jacobian, left/right Dirac residuals; discrepancy regression expects -8 for F, correction expects 0 |
| `derivative-step-scan` | Regularity numerical control | Central differences of the actual transformed function vs analytic Jacobian at three step sizes | Actual derivatives and errors; truncation O(h^2), cancellation/roundoff O(epsilon/h) |
| `single-summand-sign` | Zeta/wp definitions p.10, repeated p.12 | Differentiate the literal correction; evaluate `2*dq1(w)` at w=(2,1,0,1,0,0,0,0) against an independently specified rational vector | Nonzero defect, inputs, rational-vector numerical residual |
| `zeta-sign` | Section 4.2 pp.10-11 | Compute both signs and wp1 on cubic and radical lattices; central derivative wrt x1 vs wp1 | Zeta variants, wp1, measured and analytically predicted printed derivative defect |
| `trace-unit-index` | Thm.4.14 pp.14,17; division count p.13 | On Z^8, unit multiplicators e1,e2 have index 1, division trace excluding 0 is exactly empty; compare final formula with truncated eta | Exact zero LHS, finite predicted RHS, eta0, indices and cutoff |
| `summand-decay` | Convergence discussion pp.10-11 | Literal plus vs proposed minus for a single far-field ray, radii 8,16,32,64 | Summand norms and doubling ratios; only a ray diagnostic |

## Arithmetic and tolerances

Dimension is always 8. CPU products contract a tensor assembled from trusted
signed one-based `CK.basis` products. This is a bilinear evaluation of the
primitive, not a second oracle or a kernel test. It supports FP64 and FP32.
The exact CPU witness uses Python Fractions and CK.basis. GPU products call
compiled `CK.multiply` on CuPy arrays, with the requested real precision.
GPU initialization requires CuPy, an actual device and a loaded compiled
kernel, and fails the report if any prerequisite is missing.

**Hybrid GPU computation:** random sampling, lattice generation, q, derivatives,
conjugation, norms, finite differences, comparisons and reductions run on CPU.
Each algebra product transfers operands to the device and returns its result.
This is a scientific product replay, not a GPU performance benchmark. CPU and
GPU use the same host formulas and RNG. Native CPU dense multiplication is
not used. The source/version report describes the active implementation.

Hard residual tolerances are 2e-11 (FP64) and 3e-4 (FP32), max-component
absolute or relative as recorded. Dense transforms are normalized by the
actual RHS max norm before comparison; an absolute floor must not conceal
small Cauchy-kernel values. Counts and exact rational checks have zero tolerance.
Scientific predictions used in discrepancy regressions are labelled explicitly.

## Cutoffs and interpretation

Finite sums use all nonzero integer coordinate tuples in [-K,K]^8, multiplied
by either cubic weights or sqrt(1,2,3,6,5,10,15,30). There are 6,560 / 390,624 /
5,764,800 nonzero points for K=1/2/3. Chunking bounds memory; there is no random
lattice sampling. Algebra products and q arithmetic use requested precision;
all finite sum reductions accumulate in host float64. Chunk size and order
are recorded and may affect last digits.

At the supplied point neither lattice nor shifted derivative points hit a pole.
Finite zeta derivatives use h=1e-5 (FP64) or 1e-3 (FP32). The separate Jacobian
step scan uses (1e-3,1e-4,1e-5) or (1e-2,3e-3,1e-3), respectively. Lattice
truncation, derivative discretization and floating error are distinct effects.
Cubic symmetry can cancel first-derivative lattice sums and hide the sign
problem; the anisotropic radical lattice is an essential control.

For the trace diagnostic, eta_h is inferred from signed cubic symmetry and
`2*zeta_minus(omega_h/2)`. It is not an independent enclosure of an infinite
Legendre constant. A failure of principal-part cancellation is stronger than
this finite trace diagnostic, but still does not by itself disprove the final
trace formula under all possible interpretations. Neither cutoff stability
nor a far-field decay ratio proves normal convergence or algebraicity.
