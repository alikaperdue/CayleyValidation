# Findings: reviewed CPU and GPU evidence

The three returned reports support the sampled continuous-subnorm envelopes
and weighted stability bounds, while reproducing defects in the printed
quaternion angle construction and weighted-norm classification. They also show
numerical loss in the literal square-root formula and rounded sequential powers.
**A passing discrepancy regression reproduces a correction or counterexample;
it does not confirm the disputed printed claim.**

The [reviewed evidence](results/README.md) includes complete scientific case
payloads, a [derived summary](results/reviewed-v1/summary.json), measured source
snapshots and [checksums](results/reviewed-v1/SHA256SUMS). Original local reports
remain unchanged and Git-ignored. Review completed 2026-12-12 for PDF SHA-256
`29c5f289cf0a9c952be9851dca28aa518d2f4e30a4dcf2bc957c354755982e73`.

## Verified evidence and exact finite scope

Each report completed **22 required cases**, with no execution failures.
CPU/GPU float64 made 3,559 product calls each; GPU float32 made 3,549.
The ten-call difference comes from ten additional literal-root denominators
rounding to zero in float32, so those ten products were not evaluated.
This is an explicit numerical status, not a fallback or a skip.

All runs used dimensions `2,4,8,16,32`, four random samples per family and
dimension, seed `150501670`, cutoff `128`, and saved powers
`1,2,4,8,16,32,64,128`. Per run there are 1,440 Gelfand measurements,
2,240 weighted measurements, 130 root records (65 per formula), 160
conditioning observations, and separate exact-classification/formal-angle
records. These are finite samples, not 22 independent mathematical proofs.

Original checksums, case identifiers and coverage were verified. Parameters
match, and all 30 recorded source/binary/documentation fingerprints agree
across runs. All 236 stored input occurrences match exactly between CPU and
GPU float64; GPU float32 inputs match after float32 casting. The entire CPU
and GPU float64 scientific case payloads are identical. This does not establish
bitwise agreement on other inputs, devices or toolchains.

The validation and kernel Git heads were respectively
`38a867e33882616c7ac3e7e4bc7f5d7a43654fef` and
`1344e4a95ea718171da8edf49e83e87011613adf`. Both checkouts contained changes,
so heads alone do not identify the measured source. All 24 executable,
configuration and kernel source files named in the reports were checked and
archived byte-for-byte. Five documentation hashes identify the Stage 1 design
before these findings. The GPU binary fingerprint is
`40f0212df0194fdb100132ef2441ff47d6623c59f27fff81544ce65c7b36b1af`;
the binary is not redistributed.

The runs used Python 3.14.3, NumPy 2.5.5, CayleyKernel 0.3.0, and its Python
CPU backend. GPU evidence used an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0,
CUDA runtime 12090, driver 13000 and kernel ABI 5. Every GPU-mode algebra
product used the compiled device implementation. Input generation, root
formulas, subnorms, formal phi and logs were host calculations; operator
eigensolvers/SVD used host float64 even for float32 products. The user ran
the GPU experiments; this review launched no GPU experiments.

The optional supplied-PDF hash field is absent from the returned runs. The
actual reviewed PDF was independently hashed locally and matches the recorded
reviewed-PDF identity. Raw report hashes are listed in the evidence index.

## Agreement within the sampled scope

For Theorem 3.1/Corollary 3.1 and (3.1)-(3.3), page 5, every binary-power
subnorm measurement met its finite-k envelope plus declared numerical budget.
The maximum excess over the theoretical envelope before adding the budget
was `1.67e-16` in float64 and `8.94e-8` in GPU float32. Envelopes are
`abs(1/p-1/2)*log(D)/k` for the five lp choices and `log(1.5)/k` for the
continuous angular subnorm. This supports finite-k consistency with the Gelfand
limit, not a numerical proof of an infinite limit.

For the Section 4 weighted claims, every sampled strong-region log ratio met
bound zero; its maximum observed value was exactly zero in all three runs.
Other sampled stable weights met the declared uniform bound. Unstable controls
show growth: at k=128 the float64 real-axis `(u,v)=(0.9,1)` log ratio is
`13.3807854885`, and the imaginary-axis `(1,0.9)` ratio is `13.4861460042`,
in every tested dimension. Finite growth alone does not prove absence of a
uniform bound; the corresponding axis formulas supply that separate argument.

The stable square-root reformulation met its residual budget on all 65 inputs
per run. Maximum relative square residuals were `4.89e-16` for CPU/GPU float64
and `3.36e-7` for GPU float32. This supports numerical construction of the
Lemma 5.1 witness, page 12. Theorem 5.3 follows mathematically from existence
of square roots and the power equation; arbitrary functions were not tested.

## Disagreements and corrected statements

**The quaternion fold fails real homogeneity and the power equation.**
Theorems 3.3 and 5.2(b), pages 7-8 and 12, use the argument of
`alpha+i*|imag(q)|`, folded into `[0,pi]`. Choose an additive extension with
`phi(pi)=0`, `phi(1)=1` and `phi(p*pi+r)=r` on `Q*pi+Q`.
For the exact mathematical element `q=cos(1)+i*sin(1)`, the arguments of
`q` and `-q` fold to `1` and `pi-1`. Thus `h(-q)/h(q)=exp(-2)`, violating
real homogeneity. The folded argument of `q^4` is `2*pi-4`, giving
`log(h(q^4)/h(q)^4)=-8`.

All reports record log homogeneity defect `-2`. The k=4 quaternion power
defect is exactly `-8` in float64 and `-7.999999940395355` in GPU float32;
the exact formal defect is `-8`. The complex control has zero symbolic defect
and passes its numerical budget. Phi is evaluated on exact formal angles,
not on rounded coordinates: the exact counterexample is a deduction, while
the reports check numerical representatives. The folded function is therefore
not the claimed quaternion subnorm or submodulus. Theorem 4.3's description
as a stable subnorm fails at the subnorm prerequisite. A signed argument on
a fixed oriented complex slice restores the complex construction on that
slice; no global quaternion replacement is established here. The literal fold
was never changed in the discrepancy regression.

**Corollary 4.2 needs a hypothesis.** Page 8 omits continuity from Theorem 4.1.
For the valid complex construction `g(z)=|z|*exp(phi(arg z))`, additivity
and pi-periodicity give `g(z^k)=g(z)^k` for all k, hence strong stability.
At angle `-1`, `g(z)/|z|=exp(-1)<1`. Therefore stability does not imply
radial dominance for arbitrary discontinuous subnorms. Every sampled
negative-angle control met its numerical power-equation budget. Global
extension of phi and the counterexample are mathematical arguments; a finite
program does not implement a discontinuous function on all reals. Restoring
**continuous** in the corollary gives the equivalence of Theorem 4.1.

**The final weighted l1 classification includes the wrong boundary.** Page 10
states strong stability for `v^2>=u>=1`, but then says stable and not strongly
stable for `u>=v^2>=1`. The corrected latter condition is `u>v^2>=1`.
At `(4,2)`, the imaginary-axis square ratio is exactly `u/v^2=1` and every
report reproduces log ratio zero. At `(4.001,2)`, the same ratio is `1.00025`,
strictly violating strong stability while remaining stable. The universal
classification and boundary correction are deductions, not proofs by sampled
passing powers.

## Numerical loss in the printed square-root formula

The page 12 nonreal expression divides by `sqrt(2*(a0+|a|))`, subtracting
nearly equal quantities near the negative real axis. Each run has **26 of 65
literal-root records** outside its budget, including denominator failures.
Float64 has ten zero-denominator records (delta `1e-9` and `1e-12` in all
five dimensions); float32 has twenty (also `1e-5` and `1e-7`). Other evaluated
literal roots exceed the budget, including one seeded dense input in dimension
two. Representative dimension-two relative residuals are:

| delta in `(-1,delta,0,...)` | CPU/GPU float64 | GPU float32 |
| --- | --- | --- |
| `1e-3` | `1.1743e-10` | `4.8576e-2` |
| `1e-5` | `8.2765e-8` | zero rounded denominator |
| `1e-7` | `2.0957e-2` | zero rounded denominator |
| `1e-9` | zero rounded denominator | zero rounded denominator |

The separately named stable reformulation met every tested budget. Literal
failures concern floating-point evaluation, not the exact formula or lemma.

## Extension: off-slice error in power evaluation

Exact powers stay in `span(1,imag(a))`. Rounded sequential trajectories
acquire growing transverse components in dimensions 16 and 32, while explicit
binary squaring stays close to the radius target. Maxima below cover four
seeded inputs and eight saved powers per dimension:

| Arithmetic | Dimension | Sequential flags / 32 observations | Maximum sequential norm | Maximum transverse norm | Maximum binary log-root drift |
| --- | --- | --- | --- | --- | --- |
| CPU/GPU float64 | 16 | 3 | `1.0006742` | `3.6726e-2` | `1.11e-16` |
| CPU/GPU float64 | 32 | 4 | `1.0973e8` | `1.0973e8` | `1.39e-16` |
| GPU float32 | 16 | 4 | `1.0532e7` | `1.0532e7` | `4.47e-8` |
| GPU float32 | 32 | 8 | `7.3903e16` | `7.3903e16` | `4.28e-8` |

![Sequential and binary power norms](results/reviewed-v1/power-conditioning.png)

There were no sequential-budget flags in dimensions 2, 4 or 8. Totals were
seven flags per float64 run and twelve in GPU float32. These are descriptive
flags, not required passing assertions: the saved data includes them despite
the terminal's passing case status. No flag may be discarded as a passing test.

Sampled dimension-32 right-multiplication spectral radii range approximately
`1.39991` to `1.56454`, despite input norms close to one. Its action on the
exact slice differs from its action on general transverse perturbations.
The observations are consistent with amplification of off-slice roundoff;
they do not isolate every error source or certify a universal growth rate.
They do not test the multiplication primitive, refute power-associativity,
or identify the paper's element radius with an operator spectral radius.

The family `F(a)=u*abs(a0)+v*|imag(a)|` extends the complex strong-stability
criterion to all finite dimensions at least two: every power lies in a
complex slice, giving strong stability exactly when `v^2>=u>=1`.
The [guide](EXPERIMENTS.md) gives the argument; observations through dimension
32 support it finitely. The all-dimension conclusion rests on that argument.
Arbitrary coordinate weights and general strongly stable subnorms are not
characterized by this companion.

## Limits and optional work

No further run is needed for these scoped findings. Optional longdouble and
dimension/seed scans in [reproduction](REPRODUCE.md) can explore conditioning
further; they are outside the three reviewed returned reports. Development
reports, including preliminary failed trials, remain preserved locally and
are not promoted to reviewed evidence.

Finite samples cannot establish an infinite limit, global continuity,
uniqueness of a continuous submodulus or arbitrary-function nonnegativity.
Phi counterexamples require an additive-extension argument. The host float64
spectral solver supplies no certified eigenvalue enclosures. Budgets are
declared numerical thresholds, not proved error bounds; float32 budgets can
be comparatively broad at large dimension/cutoff. Reproduction on other GPU
toolchains must account for the published source and binary fingerprints.
