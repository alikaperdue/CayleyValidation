# Experiment guide

Completed review of three returned CPU/GPU reports; see [findings](FINDINGS.md)
and [public evidence](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md). The design below distinguishes
hypotheses, analysis controls and observed outcomes.
Source identity is in the [summary](Paper%20-%20Quasiperiodic%20Transport%20Geometry.md).

## Claims, cases and controls

| Case | Printed location | Investigation and controls | Saved evidence |
| --- | --- | --- | --- |
| `statistics` | Sections 3-5, pp.4-7; transition near 256 also p.11 | Independent normalized Gaussian triples; full-sphere primary and imaginary sensitivity ensembles; dimensions below, at and above 256. Literal raw products, plus explicitly separate normalized-branch diagnostics. No asymptotic target is used as a pass threshold. | Every input hash, cast norm and scalar coordinate; both branch norms; raw gap, dot and cosine; normalized gap; commutator norm/dot/cosine; norm ratio; printed-target residuals; per-dimension mean/SE/std/variance/RMS/absolute mean/quantiles; norm-variance bootstrap interval and `D*variance`; descriptive high-dimensional log-log slope |
| `trajectories` | Sections 6.1-6.4, pp.7-8 | Fixed full Gaussian multiplier; imaginary sensitivity; dense multiplier with scalar fixed to 0.5; known 0.2-cycles/step rotation as an analysis control. Primary right multiplication; optional left-action extension. | Pre-normalization norms at every step; lag-four residuals; nearby-orbit distances; every tangent log stretch; whole/half-window exponents; centered covariance eigenvalues and energy ranks; complete coordinate-summed periodogram and peak residual from 0.25 |
| `operators` | Future directions, p.11; mechanism extension to section 6 | Explicit real right/left action matrices at small cutoffs, using precisely the same multiplier seeds as trajectories. No claim of high-dimensional spectral reproduction. | Full singular and eigenvalue lists; normality/isometry residuals; leading eigenvalue moduli and angular frequencies; shared input hashes |
| `zero_search` | Sections 8.1-8.2, p.10; engineering question p.11 | Random two-term pairs with equal XOR offsets, with exact sparse certificates; fixed engineered pair, noncancelling sign control; dense perturbations. Random dense baseline comes from `statistics` norm ratios. | Supports, signed coefficients, exact product, finite search norms; engineered-pair and noncancelling-control residuals; perturbation scales, support counts, product norms and continuity bounds |

The `operators` and engineered/dense-perturbation probes are extensions. Sparse
search rules, scalar-biased multipliers, the control rotation and estimator
settings are specified here; they are not attributed to the paper. A passing
engineered-zero regression means a constructed cancellation was reproduced. It
does not confirm the printed observation of a positive minimum in another search.

## Arithmetic, normalization and random inputs

Use dimension `D=2^level`, zero-based CK basis (`e_0=1`) and real coefficients.
CPU calls `CK.cpu_multiply` in float64 and works without CuPy, CUDA or a compiled
GPU library. The active Python/Rust CPU backend is recorded. The CPU suite has
no GPU prerequisite. GPU mode requires a device and compiled CK library; every
dense product calls `CK.multiply` on CuPy arrays. Missing dtype-specific kernels
raise a failure. No CPU product fallback or successful skip is allowed.

All generation, normalization, transfers, reductions, tangent projections,
bootstrap resampling, FFTs and linear algebra are host-side float64. Sparse
integer certificates are always assembled on the host from trusted `CK.twist`
values, including in GPU runs; they are explicitly not GPU exact arithmetic.
Products alone run on the requested backend. These are scientific measurements,
not device-resident throughput benchmarks.

A full-sphere vector is `g/||g||` for independent standard normal coordinates.
Imaginary vectors set `g[0]=0` before normalization. The biased multiplier is
`0.5*e_0+sqrt(0.75)*u`, with unit imaginary Gaussian `u`. The control is
`cos(2*pi/5)*e_0+sin(2*pi/5)*e_1`. Starts are full-sphere unit vectors; a tangent
start is independently sampled then projected orthogonal to the start.

NumPy PCG64 streams use `SeedSequence([seed,case_index,level,trial,variant])`.
Case indices follow `statistics,trajectories,operators,zero_search`. Statistics
variants are full=0, imaginary=1; bootstrap variants are 100 and 101. Trajectory
variants follow full=0, imaginary=1, scalar_biased=2, rotation_control=3. Operators
deliberately reuse trajectory streams; sides reuse the same inputs. Sparse
search variant is 0; perturbation variant is 100 plus the unsigned integer of
the little-endian float64 delta bytes. Cases, sizes, trial counts and precision
selection do not change an existing input stream. Hashes cover float64 shapes
and little-endian pre-cast input bytes. Reproduction also requires the recorded
NumPy version. Initial cast norms are saved for the statistics case.

Each GPU product casts operands and returns the requested float32/float64 type;
the result is transferred to host float64 before subsequent analysis. Thus
float32 runs use float64 normalization/projection between rounded products.
They are mixed-precision scientific probes, not wholly float32 simulations.
CPU float32 is rejected because the trusted CPU API computes float64.

The associator is exactly `(a*b)*c - a*(b*c)`. Intermediate products and final
branches are not normalized for the literal measurement. The norm ratio divides
the product norm by the two input norms after casting. Raw dots are not cosines.
Branch-normalized diagnostics are labelled separately. Trajectory iteration is
`x <- normalize(x*v)` or, for the extension, `x <- normalize(v*x)`. It never
reassociates operator powers into element powers.

## Statistical interpretation

Report sample variance with divisor `samples-1` and mean standard error
`sample_std/sqrt(samples)`. Bootstrap intervals are 2.5/97.5 percentiles of the
sample variance of independent within-ensemble resamples (default 1000 draws).
They are descriptive and can be imprecise with small samples. The log-log fit
uses all selected dimensions at least 128 with positive estimated variance,
requires at least three such points, and records its residual RMSE. Its target
slope is -1, but it imposes no pass band and supplies no proof of a limiting law.
CPU defaults reach only two such dimensions, so an insufficient-points fit is
expected as a coverage status, not a research conclusion.

Dimension changes and target residuals are retained rather than forcing a
change point at 256. There is no printed convergence rate or quantitative
definition of "low variation" from which to derive a justified acceptance test.
Means, widths and independent seed scans are needed before discussing a
transition. Multiplicity and finite sampling limit any retrospective selection
of a visually attractive cutoff.

## Trajectory analysis and discretization

Save `steps` states after multiplication, drop the first `burn_in`, center each
coordinate, and use covariance divisor equal to retained sample count `T`.
Diagonalize `X*X.T/T` when `T<=D`, otherwise `X.T*X/T`. Tiny negative covariance
eigenvalues are recorded before clipping to zero. Covariance ranks are bounded
by `min(D,T-1)`; short trajectories alone cannot show a dimension-independent
manifold. Save the whole spectrum, top-two energy, 90/99-percent mode counts
and participation ratio `1/sum(energy_fraction^2)`.

FFT uses all centered coordinates, a rectangular window, no zero padding, one
sample per product, and the sum of squared real-FFT magnitudes over coordinates.
DC is excluded. One-sided energy doubles interior frequency bins, not Nyquist.
This avoids choosing a favorable coordinate or PCA component. Frequencies have
resolution `1/T` cycles per step. Finite windows, leakage, transients and near
degenerate eigenmodes can shift the peak; a narrow peak is not a proof of an
irrational rotation. The 0.2 rotation control must peak within `2/T`, have
top-two PCA energy at least `1-tolerance`, and tangent rate within `4*tolerance`.

For the linear map `M`, set `y=M*x`, `q=y/||y||`. The derivative of normalization
gives `DF_x(w)=(M*w-q*<q,M*w>)/||y||`. Renormalize `w` each step and accumulate
log lengths; report their average after burn-in and in both half windows. This
estimates one generic tangent direction's finite-time exponent, not a complete
Lyapunov spectrum or a rigorous largest exponent. A second nearby orbit starts
at `normalize(x+delta*w)` and is not reset; its distances reveal saturation.
If rounding collapses a tangent or makes normalization unresolved, save a failed
report, not an invented exponent. Longer-window scans address transients and
frequency resolution. No continuous-time conclusion is implied.

## Structured searches and perturbations

Sample distinct nonzero indices `i,j,k`, reject any repeated/zero fourth index,
and set `ell=i xor j xor k`. Then `i xor j = k xor ell`. Independently choose
signs in `A=e_i +/- e_j`, `B=e_k +/- e_ell`. Enumerate the four trusted basis
products with integer coefficients on CPU; save the exact sparse product and
the rounded dense product residual after unit normalization (divide by 2).
This search is finite and intentionally differs from the unspecified printed
search. It is not a multiplication-table validation.

The fixed candidate is `A=e_3+e_10`, `B=e_6-e_15`; evaluate it as printed here,
without changing signs to obtain cancellation. A sign-flipped `B=e_6+e_15`
is a noncancelling control. With `a=A/sqrt(2)`, `b=B/sqrt(2)`, form unit dense
perturbations of `a+delta*u`, `b+delta*v`, using independent full-sphere `u,v`.
Report actual nonzero counts after casting. If the exact candidate product is
zero, bilinearity and the conservative coordinate Cauchy-Schwarz bound
`||xy||<=sqrt(D)||x||||y||` yield

```
||normalize(a+delta*u) * normalize(b+delta*v)||
  <= sqrt(D)*(2*delta+delta^2)/(||a+delta*u||*||b+delta*v||).
```

This is a deduction at fixed finite dimension. Near-zero measurements below
the numerical allowance are labelled unresolved. Neither a finite random
minimum nor these constructed examples quantify manifold dimension or generic
probability of near-annihilation.

## Tolerances, cutoffs and outcome semantics

Arithmetic allowance is `32*eps(product_dtype)*D*max(1,scale)`, with squared
branch norm scale for Euclidean analysis and leading squared singular value
for operator residuals. This is a conservative heuristic, not a rigorous
forward-error bound or a statistical acceptance band. Exact integer certificate
zeros use no numerical threshold. Tolerances grow with dimension and are weaker
in float32; the reports retain all raw residuals.

Dense levels may be 4-13 (16-8192 coordinates) on either backend. CPU defaults
stop at level 8 for practicality; GPU runs through level 11 cover the main
printed range. Operators are capped at levels 4-6 (16-64), with full host
eigensolves. No finite scan proves an asymptotic law. The direct dense pair
budget is saved and requires `--allow-expensive` above two billion scalar-pair
contributions. A wider cutoff is an explicit expense decision, not an inferred
algorithmic speedup.

`passed` means every requested case produced all expected rows and the named
analysis/positive controls passed. It does not mean agreement with printed
targets. Printed residuals do not fail a run. A failed run retains completed
rows and safe diagnostic codes; later cases still run after an ordinary case
exception. Hard termination may leave a valid checkpoint with `state=running`.
Return that checkpoint too. See [reproduction](REPRODUCE.md).
