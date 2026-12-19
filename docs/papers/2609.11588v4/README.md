# Research companion: 2609.11588v4

**Complete: eight returned protocol-2 CPU/GPU report sets reviewed on
11 December 2026; 4,036 passing measurement records across four precisions.**
No contradiction of a printed algebraic formula was found within the tested
scope. Explicit near-zero-divisor witnesses show roughly 54.6% product-relative
error despite passing norm-scaled checks. Blocked accumulation improves some
sampled errors and worsens others; finite agreement proves no universal bound.

- [Paper summary, hypotheses, equations, and reviewed PDF SHA-256](2609.11588v4.md)
- [Findings and limitations](FINDINGS.md)
- [Experiment-to-claim mapping, controls, tolerances, and cutoffs](EXPERIMENTS.md)
- [Reproduction, GPU prerequisites, optional scans, and report audit](REPRODUCE.md)
- [Current public measurements, numerical witnesses, source snapshots, and checksums](results/campaign-20261210/README.md)
- [Preparation and final verification results](PREPARATION.md)
- [Executable experiments and reviewers](../../../tests/papers/arxiv_2609_11588v4/)

The paper is Harrison Lemley's *Quasilinear multiplication in the
Cayley-Dickson tower*, arXiv:2609.11588v4, dated 19 November 2026, 43 pages.
The source PDF is not redistributed. The companion treats CayleyKernel
multiplication and basis products as trusted primitives.

The current campaign uses seed 260911588, three samples per family, numerical
dimensions 2-256, and exact binary-input references through dimension 32.
Each precision has 87 numerical fixtures and 51 exact-reference fixtures.
CPU mode needs no device. GPU mode requires a device and compiled kernel and
has no CPU fallback. All paper QL calculations and references are host-side;
the GPU executes CK.multiply. These are numerical comparisons, not GPU QL
speedup measurements. Only the user ran the GPU experiments.

The auditor verified report checksums, complete case identities, all 21
recorded source identities, numerical precision and tolerance consistency,
paired host measurements, and independently regenerated input fingerprints
matching every recorded uploaded-device readback. Original raw reports remain
unchanged under the Git-ignored validation-output/ tree. Public extracts omit
timings, timestamps, raw transcripts, local paths, and environment metadata.
Fresh runs must use new output directories; see [REPRODUCE.md](REPRODUCE.md).

The pre-existing [historical findings](FINDINGS-HISTORICAL.md) and
[historical evidence](results/README.md) are preserved separately and are not
pooled with this campaign. The earlier [v1 companion](../2609.11588v1/README.md)
is also separate. No additional experiment is required for the stated finite
findings. No commit or push has been made.
