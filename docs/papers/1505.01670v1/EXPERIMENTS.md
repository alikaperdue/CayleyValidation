# Experiment guide

This campaign uses [trusted CayleyKernel products](../../../tests/papers/radius_1505_01670v1/experiments.py).
It tests paper-specific functions and numerical evaluation strategies, not
CayleyKernel or elementary tower properties. The [findings](FINDINGS.md) analyze
the three returned runs; [public evidence](results/README.md) preserves their
scientific measurements and measured source identities.

## Claim map

| Case identifier | Printed location | Measurement and control | Interpretation |
| --- | --- | --- | --- |
| `gelfand_dD` | Theorem 3.1, Corollary 3.1, (3.1)-(3.3), page 5 | Logarithm of `f(a^k)^(1/k)/|a|` for six continuous subnorms; scalar and imaginary-axis controls plus seeded dense inputs | Finite convergence envelopes, not proof of the limit |
| `weighted_dD` | (4.1), (4.2), pages 8-10; open question page 11 | Logarithm of `F(a^k)/F(a)^k`, seven weight pairs, exact axes, two fixed non-axis angles and seeded angles/directions | `D=2` tests the weighted l1 claims; larger D extends to real/imaginary-length weights |
| `exact_classification` | Final paragraph page 10 | Rational boundary `u=4,v=2`, ratio `u/v^2=1`, overlapping printed predicates | Exact classification deduction on host; a correction regression |
| `angle_discrepancies` | Theorems 3.2-3.3, (3.9)-(3.12), pages 7-8; Corollary 4.2, Theorems 4.2-4.3, pages 8-10; Theorem 5.2, page 12 | Formal phi, complex positive/negative-angle controls, folded quaternion powers, negative real scaling | Distinguishes valid complex behavior from the quaternion fold defect |
| `roots_dD` | Lemma 5.1 formula, page 12; motivation Theorem 5.3 pages 12-13 | Literal and stable root formulas, residual `(b*b)-a`, scalar/zero controls, six distances to negative real axis and seeded dense inputs | Tests numerical accessibility of the square witness; not arbitrary functions |
| `conditioning_dD` | Numerical extension of (3.2), page 5, and (4.1), page 8 | Sequential vs binary powers, transverse departure from the original slice, right multiplication operator spectrum and largest singular value | Quantifies evaluation conditioning; an operator spectrum is not the paper's element radius |

Theorem 2.3 supplies the target radius. We do not add minimal-polynomial,
basis-table, or power-associativity regression tests. General matrix-algebra
claims, arbitrary discontinuous functions, and results in the references are
outside the executable scope.

## Inputs, arithmetic and parenthesization

Default dimensions are `2,4,8,16,32` (levels 1-5), seed `150501670`, four
random samples per case/dimension, cutoff `128`. RNG streams use NumPy
`SeedSequence([seed,dimension,case])` with case numbers 1-4 for Gelfand,
weighted, roots, conditioning. Store represented inputs as decimal strings;
compare these as well as parameters when pairing CPU/GPU runs.

CPU float64 calls `CK.cpu_multiply`. CPU longdouble extends the trusted
`CK.twist` signs bilinearly with NumPy longdouble accumulation. The report
records effective precision: on some platforms longdouble gives no extra
mantissa bits. GPU float32/float64 calls compiled `CK.multiply` for every
algebra product and transfers results back to the host. There is no CPU product
fallback in GPU mode. These runs are correctness/conditioning experiments,
not transfer-inclusive performance benchmarks.

Input generation, root formulas, vector operations, subnorm evaluation, logs,
formal rational phi and classification all run on the host. Operator
eigenvalues and singular values use a host **float64** NumPy solver in every
mode, including longdouble. No claim of an entirely device-resident or
entirely extended-precision calculation is made.

Main cases precompute `s0=a`, `s(j+1)=(s(j)*s(j))`. Exponents that are powers
of two use these explicit squares; a non-power-of-two cutoff left-folds its
set-bit factors in increasing bit order. For example `a^7=((a*(a*a))*((a*a)*(a*a)))`.
No intermediate renormalization or projection takes place. The conditioning
case additionally uses `p1=a`, `p(j+1)=(p(j)*a)` and records observations at
`k=1,2,4,...,cutoff`, including the cutoff when it is not a power of two.
Roots use the single product `(b*b)`.

## Gelfand envelopes and stability

For `p=1/2,1,2,4,infinity`, norm equivalence and the paper's single-element
power identity give the conservative log envelope
`abs(log(f(a^k)^(1/k)/|a|)) <= abs(1/p-1/2)*log(D)/k`, with `1/infinity=0`.
The additional continuous subnorm
`f(a)=|a|*(1+a0^2/(2*|a|^2))`, extended by zero, has envelope `log(1.5)/k`.
The report retains each signed residual and theoretical envelope separately.
Inputs are normalized once in host float64, then cast to selected precision;
the comparison uses the actual represented input length.

Weights are `(0.9,1),(1,0.9),(1,1),(4,2),(4.001,2),(1.5,1.5),(3,1.5)`.
For the complex weighted l1 norm, the printed strong region is
`v^2>=u>=1`; the continuous stable region is `u>=1,v>=1`. For stable weights,
`F(x)<=max(u,v)*sqrt(2)*|x|` and `F(a)>=|a|` give the uniform log bound
`log(max(u,v)*sqrt(2))`. Strong weights use log bound zero. Unstable
weights retain measured growth without requiring a finite sample to diverge.

For the higher-dimensional family `F(a)=u*abs(a0)+v*|imag(a)|`, every power
stays in the exact complex slice generated by `a`. Necessity of `u>=1`
follows from squaring a real axis element; necessity of `v^2>=u` follows
from squaring an imaginary axis element. For sufficiency in the slice,
the triangle inequalities for complex multiplication compare coefficients
`u` with `u^2`, and `u` with `v^2`; the cross coefficient `v` is bounded by
`u*v`. Thus `F(x*y)<=F(x)*F(y)` on the slice if `v^2>=u>=1`, implying strong
stability of powers. This is a deduction for this family only, not for general
products or arbitrary weights in higher Cayley-Dickson algebras.

## Formal discontinuous-function controls

Use only angles `p*pi+r` with rational `p,r`; store both coefficients exactly.
`phi(p*pi+r)=r` is well-defined on this space since pi is irrational. Branch
selection uses host float64 with a required distance of at least `1e-8` from
0, pi and 2*pi. It never infers phi from a rounded angle. The primary
quaternion witness uses theta=1 and k=4: symbolic log defect `-8`.
The real scalar `-1` gives log homogeneity defect `-2`. Complex positive-angle
powers have zero symbolic defect. Complex angle `-1` has phi of the kth power
equal to `-k`, giving a power-equation control below the radius.

The complex construction globally extends to a stable submodulus by the
additive-extension argument. A finite formal sample cannot prove global
stability or global discontinuity. The quaternion fold is preserved literally;
no signed-angle replacement is passed off as verification of it.

## Square roots and precision

Scalar cases `0,1,-1` use the paper's separate scalar branches, with the zero
root explicitly included. Nonreal negative-axis cases are
`a=(-1,delta,0,...)` for `delta=1e-1,1e-3,1e-5,1e-7,1e-9,1e-12`.
The literal page 12 expression uses the selected precision and retains a
`zero_rounded_denominator` status instead of silently changing formulas.

The separate stable expression uses `s=|imag(a)|`, `r=hypot(a0,s)`.
For `a0<0`, put `t=sqrt((r-a0)/2)`, `b0=s/(2*t)`,
`imag(b)=imag(a)*t/s`. For `a0>=0`, put `b0=sqrt((r+a0)/2)` and
`imag(b)=imag(a)/(2*b0)`. In exact arithmetic it is equivalent to the
printed nonreal expression. Record the root and
`max(abs((b*b)-a))/max(1,|a|)` for both formulas. Literal numerical loss
is descriptive; stable-root residuals must meet the numerical budget.

## Tolerances, conditioning and interpretation

The base absolute budget for bounded quantities is `64*eps*D*max(1,k)`.
This is an explicit conservative numerical budget, not a proved forward-error
bound. Formal-angle comparisons additionally allow `16*eps_float64*k` because
their trigonometric inputs and branch coordinates use host float64.
No tolerance is used for the exact rational classification or phi defects.

The conditioning case constructs columns `e_j*a` of the right multiplication
operator, measures its spectrum and gain on the host, and records the norm
of the component of each sequential power outside `span(1,imag(a))`.
Binary-power drift must meet the budget. Sequential drift is a **descriptive
numerical flag**, not a required passing assertion: `passed` at case level
does not mean all sequential powers met the budget. Read
`sequential_within_budget`, `finite`, transverse norms and differences.
Nonfinite numerical measurements are JSON null, with explicit finite flags.
The operator can amplify off-slice perturbations even when exact powers stay
in the slice; machine observations alone cannot prove causation or a theorem.

Cutoffs truncate an infinite-power question. Finite angles and random samples
can miss narrow violating regions. The default controls deliberately include
the equality boundary and exact imaginary axis. Increasing precision, changing
seed, or extending dimension/cutoff addresses numerical sensitivity, not
universal validity. No discretization of an infinite-dimensional algebra or
global Cauchy function is claimed.
