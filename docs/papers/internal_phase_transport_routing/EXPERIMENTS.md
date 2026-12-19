# Experiment specification

## Claim map

| Case | Printed source | Experiment and limits |
| --- | --- | --- |
| `certificate` | p. 2, sections 1.4 and 1.5: invariant extraction | Exact sparse host witness `a=e3+e10`, `b=e6-e15`, with zero-based indices; record `a*b`, `a*(a*b)` and `(a*a)*b` at requested dimensions. The check passes only when the recovery obstruction is reproduced. This does not confirm the printed law. |
| `unbinding` | p. 2, invariant left unbinding; similarity approximately -0.60; nested bracket walls | Measure literal `a*(a*b)`, separately `conjugate(a)*(a*b)`, reassociation gap, and `a*(a*(b*c))` versus `a*((a*b)*c)`. Compare both nested readouts with `-(b*c)`. Record cosine residual from -0.60 without inventing an acceptance band for the approximate printed number. |
| `orbit` | p. 2, fixed frequency 0.25 and deterministic four-cycle | Iterate `x[k+1]=(a*x[k])/norm(a*x[k])`; measure all lag-four residuals, lag-two cosines, raw product norms and total-coordinate FFT. No claim that the prose uniquely specifies this recurrence. |
| `capacity` | p. 2, load 15, noise 0.18, SNR 15, levels 12/18/20, SNR 372.10 | Independent full-sphere roles/fillers; sweep prefixes of 1, 8, 14, 15, 16, 32 bound pairs. Report raw and sign-corrected retrieval cosines, in-bundle competitor scores, independent heldout scores, RMS noise and explicitly defined SNR. Optional large runs investigate the printed dimensions under this protocol. |

## Sampling and controls

Dense dimension is exactly `D=2**level`. PCG64 streams use
`SeedSequence([seed,case_index,level,trial,variant])`, with fixed case order
`certificate,unbinding,orbit,capacity`. Each full vector is a normalized
independent Gaussian. CPU/GPU and precision scans use the same host inputs;
reports include input hashes before dtype conversion. Compare only shared
case/level/trial/kind or load keys. Changing selected levels or cases does not
change shared inputs. The capacity stream builds a shared prefix up to the
maximum load; heldout vectors have a separate load-specific stream.

Unbinding and orbit use five role/filler ensembles:

- `full`: full-sphere roles and fillers.
- `imaginary`: role scalar coordinate zeroed, then renormalized; fillers full.
- `scalar_biased`: role scalar 0.5, imaginary-part norm sqrt(0.75); fillers full.
- `quaternion_control`: role `e1`, fillers supported on coordinates 0-3.
- `rotation_control`: role `0.5+sqrt(0.75)*e1`, fillers supported on 0-3.

The quaternion controls test analysis and orchestration of paper-specific
recovery and frequency measurements. They are not tests of kernel arithmetic.
The first has `a*(a*b)=-b` and a four-cycle; the second has readout cosine -0.5
and orbit frequency 1/6. The second control checks that the analysis can detect
a frequency other than the asserted quarter turn. Neither control represents
a typical high-dimensional random input.

## Definitions and precision

Capacity binds `S=sum_i(a_i*b_i)` without normalizing products or partial sums.
The literal raw readout is `a_0*S`; the separately labelled sign-corrected
readout is `y=-(a_0*S)`. Define signal as `cos(y,b_0)`, noise as the RMS of
`cos(y,h_j)` for independent heldout unit vectors, and SNR as absolute signal
divided by noise. In-bundle non-target cosines and whether the target wins are
also recorded. For a single item, `y` must equal the clean readout computed
separately; for larger loads, `norm(y-clean)` measures crosstalk distortion.
This definition is ours; neither this SNR nor the noise floor can be equated
uniquely with the undefined printed metrics. Absolute SNR alone can hide a
wrong sign, so the signed signal must always be inspected.

CPU products use float64. GPU inputs are cast at every product to float32 or
float64; output returns to host float64 before normalization, sums, dot products
and FFT. GPU experiments therefore measure GPU products with host analysis,
not an entirely device-resident VSA engine. No CPU fallback is permitted for
dense GPU products. Sparse certificate arithmetic uses host exact integers
and trusted `twist`, including in a GPU-labelled report; compiled call counts
prevent a host-only report from passing as a GPU run.

Arithmetic controls use `32*eps(product_dtype)*D`; orbit control allowance is
multiplied by the number of steps. These conservative bounds are not precision
guarantees or acceptance bands for printed statistics. FP32 tolerances become
uninformative at very large dimensions, so use FP64 for optional levels 18/20.
Approximate claims retain signed residuals; a passing report does not imply
those residuals are small.

## Finite-time and statistical limitations

Orbit analysis discards burn-in, uses every retained state once, subtracts each
coordinate's time mean, and sums one-sided rFFT power over all coordinates.
There is no padding or taper; DC is excluded and interior bins doubled. The
retained length must be divisible by four, so 0.25 is an exact bin. The frequency
resolution is `1/retained_samples`. Leakage can still affect other frequencies.
Longer duration and burn-in scans distinguish transients from persistent
behavior; a finite lag-four residual is not an asymptotic theorem.

Capacity measurements retain individual trials and heldout scores. The default
64 heldout probes and small trial counts provide exploratory evidence, not a
sharp phase-transition estimate. Multiple seeds, more trials, and levels on
both sides of a proposed boundary are needed to assess scaling. Smaller CPU
levels are extensions below the paper's claimed range. A finite random scan
cannot establish universal invariance or a necessary dimension threshold.

The 239.19 MB memory number, linear allocator scaling and automated expansion
are not reproduced because the document supplies neither the engine nor its
measurement protocol. This companion does not substitute CK timings for that
missing implementation.
