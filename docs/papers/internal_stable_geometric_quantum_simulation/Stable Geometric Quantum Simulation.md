# Stable Geometric Quantum Simulation

## Reviewed source

- Identifier and original basename: `Stable Geometric Quantum Simulation`.
- Printed title: *Stable Geometric Quantum Simulation*; section 0.1 expands it to
  *Stable Geometric Quantum Simulation via Asymptotic Manifold Confinement in
  High-Dimensional Cayley-Dickson Algebras*.
- Printed date: May 31, 2026. Three pages, numbered 1-3. No author, bibliography,
  DOI, arXiv identifier or revision number is printed.
- PDF SHA-256: `e35e7068152ec6df8b95e15ad59547122765594671193f2329ccd687528ad6b2`.
- Review method: read all extracted text and inspect rendered pages 1-3,
  including all fourteen properties and the benchmark. Page references below
  use printed PDF page numbers. Equations and properties are unnumbered;
  property numbers are the manuscript's list numbers in section 0.3.
- The unchanged local PDF is archived in the completed-paper collection outside
  this public repository; its SHA-256 was checked before and after transfer.

## What the paper proposes

The manuscript replaces matrix-based state transformations with Cayley-Dickson
multiplication using signed XOR routing. It associates a real algebra of
size `D=2^N` with an `N`-qubit state space. It claims that dimensions at and above
`N=17` stabilize dense multiplication, suppress noise and preserve quantum-state
norm and fidelity. The architecture is called `dlm.mult`; its source, gate
encoding, inputs and benchmark protocol are absent from the supplied PDF.

## Printed claims

| Location | Claim as printed or paraphrased |
| --- | --- |
| Abstract, p.1; section 0.3, p.2, property 1 | `||ab||/(||a||||b||) -> 1`; zero divisors are bounded away from dense minima |
| Property 2, p.2 | `||(ab)c-a(bc)|| -> sqrt(2)`; heading says orthogonal associator lock |
| Properties 3-4, p.2 | `||ab-ba|| -> 2` for dense unit imaginary inputs; skew symmetry for orthogonal imaginary basis elements |
| Property 5, p.2; abstract | Energy conservation, unit norm and perfect state fidelity |
| Property 6, p.2 | Noise scales exactly as `1/D`; each doubling **increases** noise-floor metrics by exactly 3 dB |
| Properties 7-8, p.2 | Fixed multiplication forms stable rings; a four-cycle recovers alignments |
| Properties 9-10, p.2 | Noise protects peaks and transport is marginally stable |
| Properties 11-12, p.2; section 0.4 | Signed XOR basis routing and hierarchical sign geometry |
| Property 13, p.2 | A complexified Walsh-Hadamard core bypasses unspecified restrictions |
| Property 14, p.2 | Minima stay strictly positive, enabling a cryptographic noise mask |
| Section 0.5.1, p.3 | At level 17, 0.056891 s versus 0.001341 s, summarized as 42.43 times faster |
| Section 0.5.2, p.3 | Schematic state signatures are interpreted as absolute recovery under heavy noise |

The rendered ratio in property 1 has `||ab||` in the numerator. Property 9
renders the dimension as `21^7`, whereas the threshold elsewhere is `2^17`.
This companion records that inconsistency rather than silently editing it.
Property 6's word **increases** is also retained: under a power convention,
`10 log10((1/(2D))/(1/D)) = -3.0102999566 dB`, a deduction incompatible with an
increase in that same power. The paper does not define its noise-floor metric.

## Deductions that guide the experiments

These are mathematical interpretations, not returned experimental findings.

1. An arbitrary `n`-qubit amplitude vector has `2^n` complex coefficients, or
   `2^(n+1)` real coordinates before normalization and phase identification.
   A real `2^n`-dimensional Cayley-Dickson vector therefore does not supply a
   direct coordinate encoding of all such amplitudes. The PDF needs an encoding
   and gate map before its fidelity claim can be evaluated. Real squared cosine
   in these experiments is explicitly **not** quantum fidelity.
2. Signed XOR specifies where a basis-pair contribution lands. For dense inputs,
   each output is a sum over contributions. It does not by itself identify a
   dense arbitrary matrix or a quantum gate, nor establish its computational cost.
3. For fixed `a`, form the real linear map `L_a:x -> a*x` with explicit
   parenthesization. Norm preservation requires `L_a.T L_a=I`;
   four-cycle recurrence of this fixed action requires `L_a^4=I`. Powers of an
   operator differ from reassociated powers of the algebra element.
4. If a nonzero zero-product pair exists at a fixed dimension, continuity
   excludes a positive lower bound over all full-support unit imaginary pairs:
   dense imaginary perturbations can approach it. This does not determine the
   distribution or probability of small products under a specified random law.
   The reviewed reports establish exact cancellation for the explicit candidate
   pair at every tested witness level; see the separately labeled observations
   and continuity deduction in the findings.
5. Independent isotropic unit noise in a real `m`-dimensional subspace obeys
   `E[<s,eta>^2]=1/m`. For imaginary-only vectors, `m=D-1`; for the full real
   sphere, `m=D`. Shrinking projections and fixed total noise energy can coexist.
   This distinction matters when interpreting signal recovery.

## Scope and open questions

[Experiments](EXPERIMENTS.md) probe the printed norm, associator, commutator,
recurrence, confinement and noise claims. They also examine fixed-action singular
values as an extension. Low-level controls do not establish behavior at `N>=17`.
High-level sparse witnesses do not establish typical dense behavior there.
A separate expensive GPU scan samples dense level-17 inputs.

The PDF provides no operational definitions for several of properties 9-10,
12-13, no cryptographic threat model, no quantum gate map, and no reproducible
`dlm.mult` benchmark workload. Those claims remain unresolved by this companion;
they are not inferred from passing algebra probes. The reported hardware-core
count is not a device specification that can identify the original machine.
Finite samples cannot prove an asymptotic limit or justify an exact lock.

## Reviewed outcome

Four returned reports cover CPU FP64, matching GPU FP64/FP32 and a dense GPU
FP64 threshold scan at levels 15-17. At level 17, sampled means lie near the
printed targets, with finite variation well above arithmetic tolerance. The
zero-product pair persists at all tested witness levels through level 20, while
generic fixed-action recurrence and norm preservation fail at the tested lower
levels. Isotropic noise projections are compatible with ordinary sphere geometry;
they do not establish absolute recovery. These are scoped finite observations,
not proofs of asymptotic limits or quantum fidelity.

[Detailed findings](FINDINGS.md) | [Public evidence](../Stable%20Geometric%20Quantum%20Simulation/results/README.md) | [Reproduction](REPRODUCE.md)
