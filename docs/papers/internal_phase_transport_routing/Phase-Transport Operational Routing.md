# Phase-Transport Operational Routing

Completed finite-scope review of returned CPU FP64, GPU FP64 and GPU FP32 reports.
See the [findings](FINDINGS.md) and [reviewed public evidence](../Phase-Transport%20Operational%20Routing/results/README.md).

## Reviewed source

The supplied two-page PDF is dated May 31, 2026. No author, revision number,
implementation listing, data, references, or experimental protocol is printed.
Its headings describe a patent application; this companion assesses its
mathematical and computational assertions without assessing patent status.
Both pages were read completely and inspected as rendered images.

- Paper identifier / PDF basename: `Phase-Transport Operational Routing`.
- PDF SHA-256: `03214cfb5e20938269f705d75dd489afe207d64d11790a632b3f01647a5ef125`.
- [Experiment guide](EXPERIMENTS.md), [reproduction](REPRODUCE.md),
  [reviewed findings](FINDINGS.md).
- [Executable source](../../../tests/papers/internal_phase_transport_routing/experiments.py)
  and [report runner](../../../tests/papers/internal_phase_transport_routing/run.py).

The PDF remains outside this repository. Page references below are PDF page
numbers, which agree with the printed numbering. There are no numbered equations.

## What the document asserts

Page 1, sections 1.1-1.3 introduce a register-stride engine for noncommutative,
nonassociative vector symbolic binding, intended to preserve hierarchy without
external permutation bookkeeping. The discussion attributes latency and leakage
to traditional associative/commutative VSA methods, but supplies no benchmark or
specific comparator. This companion does not test that broad historical comparison.

Section 1.4, spanning pages 1-2, asserts operation from dimension 1,024 through
1,048,576, linear memory scaling, and a peak VRAM delta of 239.19 MB at maximum
scale. It then asserts left-hand invariant unbinding, an inverted phase at
frequency 0.25, a level-12 capacity boundary at 15 products, a background noise
floor near 0.18, the need for level 18 to obtain SNR above 15 under dense loads,
and an SNR of 372.10 at level 20 with linear expansion.

Page 2, section 1.5 restates the procedure: unit-shell quasi-orthogonal vectors,
binding by signed XOR routing, left multiplication to extract the second vector,
a deterministic four-cycle and constant geometric similarity near -0.60, and
automated expansion to dimension at least 262,144 when the load reaches 15.
The trusted basis formula is an input to this investigation, not a test target.

## Interpretation and mathematical questions

The document does not specify the multiplier code, the role/filler distribution,
whether roles are imaginary, normalization between operations, the exact nested
expression, a similarity definition, an SNR estimator, or an error probability.
We interpret geometric similarity as Euclidean cosine and explicitly distinguish
`a*(a*b)` from `(a*a)*b`. We also measure conjugate unbinding separately.
The spherical trajectory interpretation normalizes after each left product;
the binding and superposition experiments retain raw products.

Our sampling model uses independently normalized real Gaussian vectors. Full,
imaginary-role, and scalar-biased-role ensembles expose dependence on an unstated
role restriction. Embedded quaternion controls isolate known recoverable and
nonquarter rotation behavior. These are controlled extensions, not evidence that
the paper used these distributions.

Two deductions motivate the experiments, independently of numerical observations:

1. If a nonzero role annihilates a nonzero filler, binding erases information, so
   a universal extraction law requires restrictions excluding such pairs. The
   certificate case constructs an exact candidate using trusted basis products.
2. For an embedded unit quaternion `a=cos(theta)+e1*sin(theta)`, repeated left
   action on its quaternion subalgebra rotates at `theta/(2*pi)` cycles per
   multiplication. At `theta=pi/2`, four steps return the state; at `theta=pi/3`,
   the frequency is 1/6. A universal frequency needs additional role restrictions.

These deductions do not determine asymptotic capacity or hardware memory use.
The [findings](FINDINGS.md) report the measured dense-random recovery errors,
role-dependent cosines and frequencies, and capacity outcomes, separately from
these arguments.

## Scope and reproducibility

CayleyKernel multiplication and basis signs are trusted. CPU experiments use
`cpu_multiply`; explicit GPU mode requires CuPy, a CUDA device, the compiled
library and the requested dtype entry point. Every dense algebra product in GPU
mode goes through `multiply`; all other calculations run on the host. Exact
sparse certificates also run on the host and are labelled accordingly.

The CPU suite covers finite smaller dimensions independently of GPU availability.
The reviewed GPU campaigns overlap these dimensions and reach the printed
level-10 and level-12 regimes. Optional capacity-only commands target levels 18
and 20, but no dense reports at those levels were returned. Their cost is
disclosed in the reproduction guide. Sparse certificates at level 20 do not
represent dense level-20 experiments.

The specific patented kernel and its memory instrumentation are unavailable.
Consequently, memory scaling, 239.19 MB, real-time latency, and automated hardware
expansion remain unverified. Measuring another multiplier's allocations would
not validate those implementation-specific assertions.
