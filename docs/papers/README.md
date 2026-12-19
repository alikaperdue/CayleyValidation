# Paper verification and saved evidence

## CayleyKernel manuscript

[Table-Free Evaluation of Cayley–Dickson Basis Signs in Constant Word Time](cayley-sign/paper.tex)
documents the sign evaluator and its verification at a pinned software
revision. Run `latexmk -pdf paper.tex` in `docs/papers/cayley-sign` to
build the manuscript. The appendix gives the commands for the C and Python
checks in that directory.

## Literature companions

### Directory conventions

Paper and chapter companions generally use `README.md` for the review,
`FINDINGS.md` for a separate findings summary where useful, and `results/`
for retained evidence. Shared Python helpers live in `tests/support/`;
paper-specific code lives in `tests/papers/`.

Two collections intentionally use a different documentation layout:

- [desktop-review/](desktop-review/README.md) is an aggregate index. Its
  `manifest.json` and `summary.json` retain historical collection provenance;
  each paper's evidence stays with that paper's review.
- [quaternionic-division-points/](quaternionic-division-points/README.md)
  indexes 17 numbered experiment reports. Those reports contain the findings,
  while `EXPERIMENT_PROMPTS.md` records the experiment specifications. They
  are separate documents with different roles; no empty results directory
  is needed when no standalone evidence files are retained.

The [basis-sign manuscript](cayley-sign/README.md) keeps its supporting
sources beside the LaTeX source, as required by its appendix and source listing.

### Scope

These companions connect published Cayley–Dickson results with reproducible
computational checks. Each review records the supplied paper version,
arithmetic conventions, tested cases, findings, and limits of coverage.
Finite checks provide evidence; they do not prove every statement in a paper.
A passing counterexample regression confirms that a discrepancy was reproduced,
not that the printed claim holds.

## Review index

The [16-paper collection](desktop-review/README.md) lists its individual
reviews, test modules, and saved results. It includes work on doubling
products, twist formulas, algebra structure, polynomial roots, tensorial
networks, and quasilinear multiplication, alongside earlier reviews of
adjacent topics. Consult that index for the collection's scope and history.

The other companions are listed below. Follow each review for findings,
version details, reproduction commands, and saved evidence.

| Paper or article | Review and computational focus |
| --- | --- |
| [0704.0112v3](0704.0112v3/0704.0112v3.md) | de Marrais, *Placeholder Substructures III*: reviewed CPU/GPU FP64 and GPU FP32 evidence (3,528 dense product measurements); finite recursion/count agreement, literal S=48 recipe discrepancy, units/toggle qualifications and 63-box S=57 extension; [experiments](0704.0112v3/EXPERIMENTS.md), [commands](0704.0112v3/REPRODUCE.md), [findings](0704.0112v3/FINDINGS.md), [evidence](0704.0112v3/results/reviewed-campaign1/README.md) |
| [10.1007_s12559-009-9009-8](10.1007_s12559-009-9009-8/10.1007_s12559-009-9009-8.md) | Kanerva, *Hyperdimensional Computing*: 196 reviewed CPU/GPU FP64/FP32 records; concentration/noise and compositional arithmetic, printed count/probability corrections, finite retrieval and an exact CD binding-extension counterexample. [Commands](10.1007_s12559-009-9009-8/REPRODUCE.md), [findings](10.1007_s12559-009-9009-8/FINDINGS.md), [evidence](10.1007_s12559-009-9009-8/results/reviewed-v1/README.md). |
| [jcbi-617-0702-2024](jcbi-617-0702-2024/jcbi-617-0702-2024.md) | Zahid et al., finite-field algebra counts: 66 reviewed CPU/GPU FP64/GPU FP32 records; count agreement, corrected coordinate intersection and composition counts, and higher-dimensional inverse/zero-divisor overlap. [Commands](jcbi-617-0702-2024/REPRODUCE.md), [findings](jcbi-617-0702-2024/FINDINGS.md), [evidence](jcbi-617-0702-2024/results/reviewed-v1/README.md). Preserves the separate older 617-0702-2024 companion. |
| [10.1112_blms_bdq072](10.1112_blms_bdq072/10.1112_blms_bdq072.md) | Ünlü and Yalçın, *Quasilinear actions on products of spheres*: 240 reviewed CPU/GPU FP64 and GPU FP32 records; combined constraint ranks, fixed fibres, omitted-constraint witness and vector-rank wording correction; [experiments](10.1112_blms_bdq072/EXPERIMENTS.md), [commands](10.1112_blms_bdq072/REPRODUCE.md), [findings](10.1112_blms_bdq072/FINDINGS.md), [evidence](10.1112_blms_bdq072/results/reviewed-v1/README.md) |
| [1707.07318v4](1707.07318v4/1707.07318v4.md) | Bales, *The Cayley-Dickson doubling products*: reviewed CPU/GPU FP64 and GPU FP32 evidence (444 records); two printed recurrence corrections, finite tree/ratio/family agreement and exact Moufang witnesses; [commands](1707.07318v4/REPRODUCE.md), [findings](1707.07318v4/FINDINGS.md), [reviewed evidence](1707.07318v4/results/reviewed-baseline1/README.md) |
| [2511.12664](2511.12664/2511.12664.md) | *Quantum hyperdimensional computing*: 531 reviewed CPU FP64/GPU FP64/GPU FP32 records; finite binding/QFT/interference agreement, RMS collisions, LCU limits, Table 1 disagreement, synthetic dimension scans and an FP32 tie correction; [commands](2511.12664/REPRODUCE.md), [findings](2511.12664/FINDINGS.md), [evidence](2511.12664/results/reviewed-v1/README.md) |
| [hal-01552462v1](hal-01552462v1/hal-01552462v1.md) | *A hybrid approach for computing products of high-dimensional geometric algebras*: reviewed CPU/GPU FP64 and GPU FP32 evidence for signed exterior-product recursion and bounded terminal tables; grade-bound/subtraction corrections, table-ratio discrepancy and sparse CPU extension through dimension 24; [commands](hal-01552462v1/REPRODUCE.md), [findings](hal-01552462v1/FINDINGS.md), [evidence](hal-01552462v1/results/reviewed-v1/README.md) |
| [1602.02843v3](1602.02843v3/1602.02843v3.md) | *Periodicity of the Cayley-Dickson Twists*: 875 reviewed CPU/GPU FP64/GPU FP32 and wider CPU records; finite periodicity agreement, two text corrections, bilinear reconstruction, exact query-count deduction and numerical limits; [commands](1602.02843v3/REPRODUCE.md), [findings](1602.02843v3/FINDINGS.md), [evidence](1602.02843v3/results/reviewed-campaign1/README.md) |
| [2205.07986v1](2205.07986v1/2205.07986v1.md) | Ren and Zhao, *Explicit Multiplication Tables of Cayley-Dickson Algebras*: reviewed exact CPU and dense GPU FP64/FP32 evidence; two v1 text discrepancies, last-step split/associator extension, and a successful FP32 retry after a host reporting fix; [commands](2205.07986v1/REPRODUCE.md), [findings](2205.07986v1/FINDINGS.md), [evidence](2205.07986v1/results/README.md) |
| [10.3390/math12070996](10.3390_math12070996/10.3390_math12070996.md) | *Towards a Generalized Cayley-Dickson Construction through Involutive Dimagmas*: reviewed CPU/GPU FP64 and GPU FP32 evidence; classical-specialization, sign, closure, series and involution obstructions, a separate 3D extension, and a function-domain closure correction; [commands](10.3390_math12070996/REPRODUCE.md), [findings](10.3390_math12070996/FINDINGS.md), [evidence](10.3390_math12070996/results/README.md) |
| [Phase-Transport Operational Routing (2026-05-31)](Phase-Transport%20Operational%20Routing/Phase-Transport%20Operational%20Routing.md) | Reviewed CPU/GPU FP64 and GPU FP32 evidence: exact recovery obstruction, role-dependent similarity/frequency, finite spectral concentration and level-12 capacity under an explicit SNR definition; [findings](Phase-Transport%20Operational%20Routing/FINDINGS.md), [commands](Phase-Transport%20Operational%20Routing/REPRODUCE.md), [evidence](Phase-Transport%20Operational%20Routing/results/README.md) |
| [Paper - Quasiperiodic Transport Geometry (2026-05-27)](Paper%20-%20Quasiperiodic%20Transport%20Geometry/Paper%20-%20Quasiperiodic%20Transport%20Geometry.md) | Reviewed CPU/GPU FP64 and GPU FP32 evidence: concentration and harmonic confinement, qualified transition/scaling conclusions, scalar-sensitive frequency and exact engineered cancellation; [commands](Paper%20-%20Quasiperiodic%20Transport%20Geometry/REPRODUCE.md), [findings](Paper%20-%20Quasiperiodic%20Transport%20Geometry/FINDINGS.md), [evidence](Paper%20-%20Quasiperiodic%20Transport%20Geometry/results/README.md) |
| [Stable Geometric Quantum Simulation (2026-05-31)](Stable%20Geometric%20Quantum%20Simulation/Stable%20Geometric%20Quantum%20Simulation.md) | Reviewed CPU/GPU FP64 and GPU FP32 evidence, including dense levels 15-17: approximate concentration, finite deviations from exact locks, zero-product witnesses through level 20, fixed-action recurrence failures and noise-model limits; [findings](Stable%20Geometric%20Quantum%20Simulation/FINDINGS.md), [public evidence](Stable%20Geometric%20Quantum%20Simulation/results/README.md) |
| [2606.27798v3](2606.27798v3/2606.27798v3.md) | *Involutions in the Cayley-Dickson construction*: reviewed CPU/GPU FP64 and GPU FP32 evidence; exact finite parameter sets, corrected proof witness, nilpotent shears, Table 1 dimensions and selected nonstandard-branch ranks |
| [2611.39853v1](2611.39853v1/2611.39853v1.md) | *Quasilinear multiplication in Cayley-Dickson loop algebras*: reviewed CPU/GPU FP64 split/central products, chain-error comparisons and exact binary-field/lifting evidence; FP32 reporting failure repaired, with floating evidence unavailable |
| [math/0512517v1](0512517v1/0512517v1.md) | *Constructing zero divisors in the higher dimensional Cayley-Dickson algebras*: reviewed CPU/GPU FP64 and GPU FP32 evidence; exact unit-value/nullity and Stiefel counterexamples, determinant/spectral-lift corrections, reflection kernel obstruction and numerical rank limits |
| [Hanson (2024), Chapter 13](visualizing-more-quaternions-ch13/README.md) | *Visualizing More Quaternions*: rotation-learning controls, alignment oracles, and higher-dimensional certificates |
| [math-0702075v2](math-0702075v2/math-0702075v2.md) | *Large Annihilators in Cayley-Dickson Algebras II*: reviewed CPU/GPU FP64 and GPU FP32 evidence; D-locus dimensions, off-locus kernels, fixed-family maximality, projection/uniqueness counterexamples and rank-resolution limits; [commands](math-0702075v2/REPRODUCE.md), [findings](math-0702075v2/FINDINGS.md), [evidence](math-0702075v2/results/README.md), [historical review](math.0702075/README.md) |
| [0704.0112v3](0704.0112/README.md) | *Placeholder Substructures III*: bit-rule tables, zero divisors, and recipe constructions |
| [0907.2047v3](0907.2047/README.md) | *The Basic Subalgebra Structure of the Cayley-Dickson Algebra of Dimension 32*: basis products and subalgebra tables |
| [Ünlü and Yalçın (2010)](quasilinear-actions-products-spheres/README.md) | *Quasilinear actions on products of spheres*: algebraic identities and finite frame examples |
| [1505.01670v1](1505.01670v1/1505.01670v1.md) | *On the Radius in Cayley-Dickson Algebras*: reviewed CPU/GPU float64 and GPU float32 evidence; finite subnorm/stability agreement, quaternion-fold and weighted-boundary corrections, root cancellation and off-slice sequential-power amplification; [commands](1505.01670v1/REPRODUCE.md), [findings](1505.01670v1/FINDINGS.md), [evidence](1505.01670v1/results/README.md); [historical review](1505.01670/README.md) retained |
| [1912.01351v1](1912.01351v1/1912.01351v1.md) | *Function Theories in Cayley-Dickson algebras and Number Theory*: reviewed CPU/GPU FP64 and GPU FP32 evidence; exact two-sided identity/regularity counterexamples, corrected brackets, zeta sign and finite trace limits; [commands](1912.01351v1/REPRODUCE.md), [findings](1912.01351v1/FINDINGS.md), [evidence](1912.01351v1/results/README.md), [historical review and evidence](1912.01351/README.md) |
| [617-0702/2024](617-0702-2024/README.md) | *Graphical and Computational Analysis of Cayley-Dickson Algebra Elements over Z_p*: finite-field products and counts |
| [2607.23613v3](2607.23613/README.md) | *General polynomials and eigenvalues over Cayley-Dickson algebras*: polynomial roots, eigenvalues, and numerical search workflows |
| [2608.28176v1](2608.28176/README.md) | *Orthogonality graphs of real Cayley–Dickson algebras. Part I*: zero-divisor graphs and exact discrepancy checks |
| [2609.11588v4](2609.11588v4/README.md) | *Quasilinear multiplication in the Cayley-Dickson tower*: reviewed protocol-2 CPU/GPU evidence, 4,036 passing records; recursion, octonion leaf, counts, selected parameters/rings, fingerprinted near-zero accuracy witnesses and mixed effects of blocked summation; historical evidence separate |
| [2609.28511v1](2609.28511v1/README.md) | *Bi-Oriented Interlaced Matrix Multiplication and an Operator Factorisation of the Quantum Harmonic Oscillator*: CPU/GPU evidence for factorization and Sylvester eigenoperators, two v1 corrections, distribution jets, and nonassociative extensions |
| [2611.20105v1](2611.20105v1/README.md) | *Embedding of Barnes-Wall lattices into Cayley-Dickson algebras*: reviewed exact CPU evidence through dimension 64, strict-inclusion quotients and lattice-bridge obstructions; FP32/FP64 GPU replay through dimension 32 |
| [2611.18691v1](2611.18691v1/README.md) | *Quaternionic Wave Numbers and the Dirac Equation*: reviewed CPU/GPU evidence for Clifford identities, sieve and propagator limitations, density-sign correction, and exact counterexamples to the printed character bound |
| [2512.07210v4](2512.07210v4/2512.07210v4.md) | *Automorphisms of Sedenions*: reviewed CPU/GPU evidence for calibration identities and coordinate-plane counts; exact 14-dimensional derivation spaces through dimension 32, proposed-map counterexamples, a dependent 49-vector list with closed 42-dimensional span, and a separate real order-three symmetry |
| [2612.13949v1](2612.13949v1/README.md) | *Hidden eigenvalues of matrices over the quaternions and other Cayley-Dickson algebras*: reviewed CPU/GPU FP64 and GPU FP32 evidence for direct sums, printed examples and Hermitian identities; exact maximal hidden-real counts at tested orders 4-8, plus a nonreal eigenvector certificate and finite-scan limits |
| [Furey, Physics Letters B 882 (2026) 141078](physletb-2026-141078/README.md) | *Standard model symmetries and the nested embeddings of R ⊂ C ⊂ H ⊂ O*: multiplication operators, Clifford relations, and symmetry constraints |
| [Quaternionic division points on curves in the Siegel threefold](quaternionic-division-points/README.md) | Rosati pairs, finite-field markings, period conics, and genus-two monodromy |

See [coefficient types and numerical scope](COEFFICIENT_TYPES.md) for the
shared FP16 and complex replay conventions. Individual reviews distinguish
checks of printed statements from extensions beyond the paper's scope.

## Visualizing More Quaternions, Chapters 2–12

| Chapter | Computational focus |
| --- | --- |
| [2](visualizing-more-quaternions-ch2/README.md) | Product matrices, scalar identities, and slerp |
| [3](visualizing-more-quaternions-ch3/README.md) | Complex pairs, reflections, and projective fixed points |
| [4](visualizing-more-quaternions-ch4/README.md) | Hemisphere projection and chart transitions |
| [5](visualizing-more-quaternions-ch5/README.md) | Rolling-ball tilts and controller commutators |
| [6](visualizing-more-quaternions-ch6/README.md) | Uniform rotation sampling and distribution checks |
| [7](visualizing-more-quaternions-ch7/README.md) | Planar alignment and line ambiguity |
| [8](visualizing-more-quaternions-ch8/README.md) | 3D cloud loss, quartic coefficients, and eigenvectors |
| [9](visualizing-more-quaternions-ch9/README.md) | Bar-Itzhack extraction and two-row fits |
| [10](visualizing-more-quaternions-ch10/README.md) | Frame alignment and chord objectives |
| [11](visualizing-more-quaternions-ch11/README.md) | Composite profiles and endpoint interpolation |
| [12](visualizing-more-quaternions-ch12/README.md) | Adjugate charts and noisy rotation extraction |

## Visualizing More Quaternions, Chapters 17–30

| Chapter | Computational focus |
| --- | --- |
| [17](visualizing-more-quaternions-ch17/README.md) | Euclidean barycentric coordinates and centroids |
| [18](visualizing-more-quaternions-ch18/README.md) | Quaternion distances and averaging |
| [19](visualizing-more-quaternions-ch19/README.md) | Spherical barycentric and dual coordinates |
| [20](visualizing-more-quaternions-ch20/README.md) | 4D point-cloud and frame alignment |
| [21](visualizing-more-quaternions-ch21/README.md) | Dual-quaternion poses and screws |
| [22](visualizing-more-quaternions-ch22/README.md) | Qubit geometry and gate lifts |
| [23](visualizing-more-quaternions-ch23/README.md) | Planar relativity and aberration |
| [24](visualizing-more-quaternions-ch24/README.md) | Complex quaternion Lorentz actions |
| [25](visualizing-more-quaternions-ch25/README.md) | ADE spherical coordinates |
| [26](visualizing-more-quaternions-ch26/README.md) | ADE rotation groups and their lifts |
| [27](visualizing-more-quaternions-ch27/README.md) | ADE generator presentations |
| [28](visualizing-more-quaternions-ch28/README.md) | Klein invariants and cyclic deformation |
| [29](visualizing-more-quaternions-ch29/README.md) | Eguchi–Hanson metric and embedding |
| [30](visualizing-more-quaternions-ch30/README.md) | Concluding quaternion identities and doubling checks |

## Running current tests

Put new chapter suites under `tests/papers/visualizing_more_quaternions_ch<N>/`
and their companion documentation under `docs/papers/visualizing-more-quaternions-ch<N>/`.

Run commands from the CayleyValidation repository root after following the
[setup instructions](../../README.md#quickstart).

SciPy enables the frontier solver regressions. SymPy is used by symbolic
companions. Some individual suites have fewer dependencies. See their
review pages for focused commands.

Run one companion first, for example:

```bash
python3 -m pytest -v tests/papers/arxiv_2608_28176/test_sections.py
```

The default paper selection excludes the slow cases.

```bash
python3 -m pytest -v tests/papers/
```

Use `-m "cpu and not slow"` for the host selection used by CI, `-m slow`
for expensive cases alone, and `-m ""` to include both default and slow
cases. The slow selection includes the exhaustive cell audits for 0704.0112,
the million-pair sign comparison for 2205.07986v2, the exhaustive subspace and
basis-column surveys for Physics Letters B 141078, and the level-20 dense
checks for 141078 and 2609.11588v1. Standalone runners and `unittest` keep
their own selection. The 16-paper batch has separate reproduction commands.
[Desktop review reproduction](desktop-review/README.md#reproduce-the-checks)

CPU basis operations use the Python implementation or the optional Rust
backend. See [CPU backend setup](https://github.com/alikaperdue/CayleyKernel/blob/12850af9feab89b5fb9993feeae2d8f8b0e3c0e5/rust/README.md) for backend selection.
GPU checks additionally require CuPy, a compiled kernel, and a usable CUDA
device. Missing prerequisites produce skips in the paper suites; a skip does
not validate GPU multiplication. A numerical mismatch or missing required
entry point after prerequisites succeed is a failure, not an expected skip.

Tests run without the original PDFs. Some companions retain a `run` module
for generating reports. Its `--paper` option hashes a local PDF for provenance.
Consult the companion's `--help` for whether `--output` expects a directory
or a JSON filename. Choose a fresh output location to preserve earlier evidence.

Published certificates, such as the portable eigenpair vectors for arXiv
2607.23613, live under the corresponding review's `results/` directory.
The eigen workflow tests use synthetic archives generated under pytest's
temporary directory. [Eigenpair witness provenance](2607.23613/FRONTIER.md)

## Reading results and coverage

Each companion identifies its arithmetic: exact integers, rational numbers,
finite fields, symbolic expressions, or numerical arrays with tolerances.
Agreement in one setting does not establish a claim in another. CPU checks
using `twist()` or `basis()` and independent references are distinct from
device checks of `multiply()`.

`twist()` takes zero-based nonnegative indices. `basis()` takes nonzero,
signed one-based labels. A doubling level `n` describes dimension `2^n`;
sparse checks at large levels store selected terms and large integer indices,
whereas dense experiments allocate coefficient arrays. Large sparse levels
do not imply that a dense vector of that dimension was constructed.

Counterexample tests, controls, sampled cases, and exhaustive finite ranges
have different meanings. Consult the review and findings before interpreting
a pass count as support for a paper's general conclusions.

## Historical snapshots

Committed JSON, CSV, SVG, and retained text logs describe particular runs.
Their environments, outcomes, timestamps, source hashes, and PDF hashes apply
to those runs. Later source changes and added tests can change coverage and
counts. A recorded GPU pass does not establish GPU execution in a new
environment. A test that was not selected is distinct from a test that ran
and reported a skip.

Saved source hashes may refer to retired report-generation helpers or use
paths relative to the original test package. Preserve those hashes as
provenance; do not recompute them or relabel old results as a new run merely
to match the current checkout.

For the 16-paper collection, the individual per-paper snapshots and the older
[aggregate](desktop-review/summary.json) describe different runs. The
[collection index](desktop-review/README.md) explains their differing counts.
Use the linked per-paper evidence for the outcomes summarized there.
