# Quasiperiodic Transport Geometry in High-Dimensional Recursive Systems

**Status: completed review of returned CPU FP64, GPU FP64 and GPU FP32 reports.**

The [findings](FINDINGS.md) support finite concentration and harmonic confinement,
qualify the proposed transition and variance law, and document frequency
sensitivity and exact engineered cancellation. Reviewed measurements, checksums
and measured sources are in [public evidence](../Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md).

## Reviewed source

- Paper identifier / supplied basename: `Paper - Quasiperiodic Transport Geometry`.
- Author: Alika Perdue; date printed on the paper: May 27, 2026.
- Reviewed version: the complete supplied 12-page PDF, including both appendices;
  no revision identifier, DOI, bibliography, or source-code link is printed.
- PDF SHA-256: `02a45f662a03fe89e44816d57c5653d74148c43eb68d17a8402380b85b3d8f7e`.
- Review method: complete text extraction and visual inspection of all 12 rendered
  pages, including equations on pp.4-7 and 9. Page references below are PDF pages;
  section references use the inner scientific labels, rather than the additional
  outer heading numbers in this document.

This repository does not contain the source PDF. Its figure panels contain boxed
image filenames rather than embedded measurement plots. Appendix A and Appendix B
(p.12) contain instructions to include material, rather than that material. Thus
figure captions cannot supply quantitative evidence absent from the text.

## What the paper reports

The paper calls its multiplication family a Recursive Transport Algebra (RTA).
It studies normalized Gaussian vectors, generally in dimensions 128, 256, 512,
1024 and 2048, using float32 and float64 GPU calculations. One figure placeholder
on p.7 names dimension 8192, beyond the main stated range. The paper reports an
apparent change near dimension 256 and interprets it as growing dynamical
coherence with dimension.

| Printed observation | Location |
| --- | --- |
| Mean `||(a*b)*c-a*(b*c)||` approaches `sqrt(2)` and path inner product approaches zero | Sections 3.1-3.2, p.4 |
| Mean `||a*b-b*a||` approaches 2 and `<a*b,b*a>` approaches -1 | Sections 4.1-4.2, pp.5-6 |
| Mean `||a*b||/(||a||||b||)` approaches 1; its variance scales approximately as `1/D` | Sections 5.1-5.2, pp.6-7 |
| Repeated normalized multiplication by a fixed vector produces harmonic trajectories, a peak near 0.25 cycles/step, few covariance modes and near-zero Lyapunov estimates | Sections 6.1-6.4, pp.7-8 |
| Basis indices follow XOR; sign patterns are recursive; correlation with Walsh-Hadamard geometry is near zero | Sections 7.1-7.3, p.9 |
| Random and structured sparse searches did not reach near-zero products, although the latter lowered the minimum | Sections 8.1-8.2, p.10 |

Sections 9-12 (pp.10-11) offer an empirical geometric interpretation, disclaim
formal proofs of limits or universal laws, and propose zero-divisor engineering,
operator eigenmodes and invariant-subspace analysis as future work.

## Interpretation used by this companion

The PDF does not give a doubling formula for RTA, identify its software version,
or fully define `T(x,v)`. This companion explicitly chooses the standard real
CayleyKernel product, primary iteration
`F_v(x)=(x*v)/||x*v||`, and a separately labelled left-action extension. These
experiments assess that interpretation. They cannot identify the original engine
or reconstruct its historical runs from the PDF alone.

The source omits sample counts, seeds, scalar-coordinate treatment, intermediate
normalization details for associator statistics, trajectory lengths, burn-in,
FFT/PCA settings, the Lyapunov estimator and structured-search construction.
Our choices are specified in [the guide](EXPERIMENTS.md) and saved with every run.
Full real-sphere inputs are primary; imaginary inputs are a sensitivity scan.
Raw printed associator expressions are evaluated without normalizing their
branches. Branch-normalized comparisons are separate measurements, never a
replacement for the printed equation.

We do not test basis multiplication, the XOR rule, or basic Cayley-Dickson
properties. The sign-quadrant and Walsh-Hadamard comparisons are underdefined in
the PDF and are outside this companion's scope. No arbitrary sign correlation is
substituted for those observations.

## Deductions and questions motivating the design

These are analytic motivations, not observed research findings:

- A zero *mean* path inner product can arise through sign cancellation. Its
  standard deviation, RMS and absolute mean are needed to assess samplewise
  orthogonality. Likewise, an approximately unit mean norm is weaker than norm
  preservation for every pair.
- `||l-r||^2=||l||^2+||r||^2-2<l,r>` makes the branch norms essential to the
  interpretation of `sqrt(2)`. The guide keeps raw and normalized quantities apart.
- Fixed multiplication is a linear real operator before normalization. In exact
  arithmetic its normalized iterates equal `M^k*x/||M^k*x||` wherever defined;
  this follows by induction from homogeneity. Dominant eigenmodes can therefore
  offer an ordinary linear mechanism for a low-dimensional orbit. The finite
  operator probes investigate that possibility without assuming a spectral gap.
- A finite-time exponent near zero does not prove quasiperiodicity. Nearby
  bounded trajectories can also show saturation, so a renormalized tangent
  estimator and ordinary nearby distances are both recorded.
- Failure to find a zero product in a finite search does not give a positive
  lower bound. Engineered sparse pairs and dense perturbations extend the search;
  they do not refute the historical statement that a particular search missed them.

See [findings](FINDINGS.md) for reviewed outcomes and limitations,
[experiments](EXPERIMENTS.md) for numerical scope, and
[reproduction](REPRODUCE.md) for complete run commands.
