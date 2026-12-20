# Paper verification and saved evidence

The 44 companions below each have one documentation directory and one test
package. Select an identifier for the documentation or **Tests** for the
Python source. Each guide describes the checks, their limits and any saved
evidence. [Run the tests](#running-current-tests) or
[interpret a saved run](#historical-snapshots).

## Review index

The first 29 entries are arXiv papers, followed by journal articles, a book,
a HAL preprint, manuscripts and patents. Version labels identify the reviewed
text. Some test packages omit the version suffix, so use the linked
package path when running a specific review.

| Documentation | Work | What the tests check | Code |
| --- | --- | --- | --- |
| [math/0311008v1](0311008v1/) | Differential characters on orbifolds and string connections I | Finite models of holonomy and gluing | [Tests](../../tests/papers/arxiv_math_0311008v1/) |
| [math/0512517v1](0512517v1/) | Constructing zero divisors in the higher dimensional Cayley–Dickson algebras | Nullity, Stiefel frames and projection kernels | [Tests](../../tests/papers/arxiv_0512517v1/) |
| [0704.0112v3](0704.0112v3/) | Placeholder Substructures III | Bit rules, zero divisors and the S = 48 recipe discrepancy | [Tests](../../tests/papers/arxiv_0704_0112v3/) |
| [math/0702075v2](math-0702075v2/) | Large Annihilators in Cayley–Dickson Algebras II | Annihilator dimensions, projections and uniqueness | [Tests](../../tests/papers/arxiv_math_0702075v2/) |
| [0907.2047v3](0907.2047/) | The Basic Subalgebra Structure of the Cayley–Dickson Algebra of Dimension 32 | Basis products and subalgebra tables | [Tests](../../tests/papers/arxiv_0907_2047/) |
| [1505.01670v1](1505.01670v1/) | On the Radius in Cayley–Dickson Algebras | Power norms, root cancellation and stability | [Tests](../../tests/papers/arxiv_1505_01670v1/) |
| [1602.02843v3](1602.02843v3/) | Periodicity of the Cayley–Dickson Twists | Sign periodicity, query counts and bilinear reconstruction | [Tests](../../tests/papers/arxiv_1602_02843v3/) |
| [1703.00144v4](1703.00144v4/) | Theoretical properties for neural networks with weight matrices of low displacement rank | Matrix reconstruction, embeddings and gradients | [Tests](../../tests/papers/arxiv_1703_00144v4/) |
| [1707.07318v4](1707.07318v4/) | The Cayley–Dickson doubling products | Twist recurrences, product families and Moufang identities | [Tests](../../tests/papers/arxiv_1707_07318v4/) |
| [1912.01351v1](1912.01351v1/) | Function Theories in Cayley–Dickson algebras and Number Theory | Identity and regularity counterexamples, brackets and traces | [Tests](../../tests/papers/arxiv_1912_01351v1/) |
| [2001.11797v4](2001.11797v4/) | A comparison of vector symbolic architectures | Bundling capacity, retrieval and binding | [Tests](../../tests/papers/arxiv_2001_11797v4/) |
| [2002.01113v1](2002.01113v1/) | Efficient Riemannian optimization on the Stiefel manifold via the Cayley transform | Cayley updates and approximation error | [Tests](../../tests/papers/arxiv_2002_01113v1/) |
| [2205.07986v1](2205.07986v1/) | Explicit Multiplication Tables of Cayley–Dickson Algebras | Twist formulas, associators and split products. The v2 tests are historical. | [Tests](../../tests/papers/arxiv_2205_07986v1/) |
| [2306.15889v4](2306.15889v4/) | Alternating roots of polynomials over Cayley–Dickson algebras | Root correspondence and a nondivision counterexample | [Tests](../../tests/papers/arxiv_2306_15889v4/) |
| [2311.02269v1](2311.02269v1/) | All Hurwitz algebras from 3D geometric algebras | Eight signatures, modified products and basis embeddings | [Tests](../../tests/papers/arxiv_2311_02269v1/) |
| [2407.00449v5](2407.00449v5/) | Fully tensorial approach to hypercomplex-valued neural networks | Structure tensors, dense layers and convolutions | [Tests](../../tests/papers/arxiv_2407_00449v5/) |
| [2503.12402v1](2503.12402v1/) | A calibration in ℝ¹⁶ and Federer’s product question | Clifford relations and evaluations on finite frames | [Tests](../../tests/papers/arxiv_2503_12402v1/) |
| [2505.11747v3](2505.11747v3/) | Structure of the Cayley–Dickson algebras | Zero-product counts and split signatures | [Tests](../../tests/papers/arxiv_2505_11747v3/) |
| [2511.12664](2511.12664/) | Quantum hyperdimensional computing | Binding, interference and retrieval collisions | [Tests](../../tests/papers/arxiv_2511_12664/) |
| [2512.07210v4](2512.07210v4/) | Automorphisms of Sedenions | Derivations, candidate maps and order-three symmetry | [Tests](../../tests/papers/arxiv_2512_07210v4/) |
| [2606.27798v3](2606.27798v3/) | Involutions in the Cayley–Dickson construction | Parameter sets, shears and branch ranks | [Tests](../../tests/papers/arxiv_2606_27798v3/) |
| [2607.23613v3](2607.23613/) | General polynomials and eigenvalues over Cayley–Dickson algebras | Polynomial roots, eigenpairs and numerical searches | [Tests](../../tests/papers/arxiv_2607_23613/) |
| [2608.28176v1](2608.28176/) | Orthogonality graphs of real Cayley–Dickson algebras. Part I | Zero-divisor graphs and exact discrepancies | [Tests](../../tests/papers/arxiv_2608_28176/) |
| [2609.11588v4](2609.11588v4/) | Quasilinear multiplication in the Cayley–Dickson tower | Recursion, operation counts and accuracy near zero. The v1 tests are historical. | [Tests](../../tests/papers/arxiv_2609_11588v4/) |
| [2609.28511v1](2609.28511v1/) | Bi-Oriented Interlaced Matrix Multiplication and an Operator Factorisation of the Quantum Harmonic Oscillator | Factorization, eigenoperators and nonassociative extensions | [Tests](../../tests/papers/arxiv_2609_28511/) |
| [2611.18691v1](2611.18691v1/) | Quaternionic Wave Numbers and the Dirac Equation | Clifford identities and counterexamples to the character bound | [Tests](../../tests/papers/arxiv_2611_18691/) |
| [2611.20105v1](2611.20105v1/) | Embedding of Barnes–Wall lattices into Cayley–Dickson algebras | Lattice inclusions and quotients through dimension 64 | [Tests](../../tests/papers/arxiv_2611_20105/) |
| [2611.39853v1](2611.39853v1/) | [Quasilinear multiplication in Cayley–Dickson loop algebras](2611.39853v1/2611.39853v1.md) | Split products, chain error and binary fields. FP32 floating evidence is unavailable. | [Tests](../../tests/papers/arxiv_2611_39853v1/) |
| [2612.13949v1](2612.13949v1/) | Hidden eigenvalues of matrices over the quaternions and other Cayley–Dickson algebras | Direct sums and hidden real and nonreal eigenvalues | [Tests](../../tests/papers/arxiv_2612_13949/) |
| [10.1007/s12559-009-9009-8](doi_10_1007_s12559_009_9009_8/) | Hyperdimensional Computing | Concentration, compositional arithmetic and retrieval | [Tests](../../tests/papers/doi_10_1007_s12559_009_9009_8/) |
| [10.1016/C2021-0-01777-6](doi_10_1016_c2021_0_01777_6/) | Visualizing More Quaternions | Chapters 1–30, from quaternion products to alignment, learning and geometry | [Tests](../../tests/papers/doi_10_1016_c2021_0_01777_6/) |
| [10.1112/blms/bdq072](doi_10_1112_blms_bdq072/) | Quasilinear actions on products of spheres | Constraint ranks, fixed fibres and finite frames | [Tests](../../tests/papers/doi_10_1112_blms_bdq072/) |
| [10.3390/math12070996](doi_10_3390_math12070996/) | Towards a Generalized Cayley–Dickson Construction through Involutive Dimagmas | Sign rules, closure, involutions and a 3D extension | [Tests](../../tests/papers/doi_10_3390_math12070996/) |
| [10.35834/MJMS/1474295358](doi_10_35834_mjms_1474295358/) | An alternate Cayley–Dickson product | Shuffle and block bases, sign formulas and bit reversal | [Tests](../../tests/papers/doi_10_35834_mjms_1474295358/) |
| [HAL 01552462v1](hal_01552462v1/) | A hybrid approach for computing products of high-dimensional geometric algebras | Exterior-product recursion, terminal tables and sparse products | [Tests](../../tests/papers/hal_01552462v1/) |
| [JCBI 617-0702/2024](jcbi_617_0702_2024/) | Graphical and Computational Analysis of Cayley–Dickson Algebra Elements over Zₚ | Finite-field counts and the overlap between invertible elements and zero divisors | [Tests](../../tests/papers/jcbi_617_0702_2024/) |
| [Phys. Lett. B 882 (2026) 141078](physletb_2026_141078/) | Standard model symmetries and the nested embeddings of ℝ ⊂ ℂ ⊂ ℍ ⊂ 𝕆 | Multiplication operators, Clifford relations and particle symmetries | [Tests](../../tests/papers/physletb_2026_141078/) |
| [cd-pruned-walsh](cd-pruned-walsh/) | Pruned Walsh transforms for real Cayley–Dickson multiplication | Finite operation counts, shell and radix products, cancellation and sign reversals | [Tests](../../tests/papers/internal_cd_pruned_walsh/) |
| [Manuscript · 2026-05-31](internal_phase_transport_routing/) | Phase-Transport Operational Routing | Recovery, similarity and spectral concentration | [Tests](../../tests/papers/internal_phase_transport_routing/) |
| [Manuscript · 2026-05-27](internal_quasiperiodic_transport/) | Quasiperiodic Transport Geometry | Concentration, harmonic confinement and cancellation | [Tests](../../tests/papers/internal_quasiperiodic_transport/) |
| [Preprint](internal_quaternionic_division_points/) | Quaternionic division points on curves in the Siegel threefold | 17 experiments on Rosati pairs, finite fields, conics and monodromy | [Tests](../../tests/papers/internal_quaternionic_division_points/) |
| [Manuscript · 2026-05-31](internal_stable_geometric_quantum_simulation/) | Stable Geometric Quantum Simulation | Concentration, zero products and recurrence limits | [Tests](../../tests/papers/internal_stable_geometric_quantum_simulation/) |
| [US 12,050,977 B2](internal_us_12050977_b2/) | Representation of an ordered group of symbols by hypervectors | Shift and shuffle encoding, bundling and collisions | [Tests](../../tests/papers/internal_us_12050977_b2/) |
| [US 2022/0019441 A1](internal_us_20220019441_a1/) | Circuits, methods, and articles of manufacture for hyper-dimensional computing systems and related applications | Bipolar encodings, rolling windows and edit distance | [Tests](../../tests/papers/internal_us_20220019441_a1/) |

## Directory conventions

Test packages under [tests/papers](../../tests/papers/) use a source prefix,
an identifier with underscores and any version suffix. Documentation matches
the package name except for arXiv papers, which use dotted numbers or legacy
IDs such as `0311008v1` and `math-0702075v2`. The Physics Letters B name uses
the year and article number. The `internal_` prefix covers manuscripts,
patents and preprints outside the other identifier schemes. The
pruned Walsh guide uses its PDF basename `cd-pruned-walsh`.

A guide may link to `FINDINGS.md`, a numbered series of reports or individual
chapter pages. Older reviews use filenames marked `HISTORICAL`. Older code
lives in a `historical/` subpackage or a test module marked `historical`.
Shared helpers live in [tests/support](../../tests/support/).

Recorded evidence stays at its original path. Some older directories contain
only saved runs. The dimagmas runner also reads five original Markdown paths
through relative symlinks to the current guides. Its evidence check verifies
the runner's exact source hash.

## Running current tests

Follow the [repository quickstart](../../README.md#quickstart), then run
these commands from the repository root. The first runs one companion.
The second runs the default selection across all papers.

```bash
python3 -m pytest -v tests/papers/arxiv_2608_28176/
python3 -m pytest tests/papers/ -q
```

The default selection excludes slow cases. Use `-m "cpu and not slow"`
for the host selection used in CI, `-m slow` for expensive cases alone
or `-m ""` for all cases. Slow checks include the 0704.0112 cell audits,
the 2205.07986v2 million-pair sign comparison and level-20 dense products.
Standalone runners and `unittest` have their own selection rules.

CPU checks can use Python or the optional Rust backend. Some checks need
SciPy or SymPy. GPU checks need CuPy, a usable CUDA device and, for kernel
calls, the compiled library. Use `-rs` to inspect skips. Only a test that
executed on the device provides evidence for that device.

The tests run without the source PDFs. Some report runners accept a local
PDF to record its hash. Check the runner's `--help` for the output format
and choose a fresh location under `validation-output/`. Use a clean checkout
for evidence checks. Extra files such as linter caches in saved directories
can cause manifest checks to fail.

## Reading results and coverage

Check the guide for the arithmetic and range of each claim. A counterexample
test passes when it reproduces the discrepancy. Sampled checks and exhaustive
checks over a finite range have different scope. See
[coefficient types and numerical scope](COEFFICIENT_TYPES.md) for FP16 and
complex replay conventions.

`twist()` uses zero-based nonnegative indices. `basis()` uses signed, nonzero
one-based labels. At doubling level `n` the dimension is `2^n`. Sparse checks
can use large indices without allocating dense vectors of that dimension.
Device tests of `multiply()` exercise a separate implementation.

## Historical snapshots

The stored JSON, CSV, SVG and text logs describe specific runs. Their source
hashes, timestamps, PDF hashes and environment details apply to those runs.
Some reference retired helpers or earlier paths. Preserve the recorded
hashes and paths when comparing a new run with an old one.

The [16-paper collection](desktop-review/README.md) lists the individual
snapshots and [reproduction commands](desktop-review/README.md#reproduce-the-checks).
Its [older aggregate](desktop-review/summary.json) describes a different run.
Use the individual snapshots for the outcomes summarized in that collection.
The [eigenpair witness guide](2607.23613/FRONTIER.md) explains the published
certificates and how they differ from the synthetic archives used by pytest.

## CayleyKernel manuscript

The project's [basis-sign manuscript](cayley-sign/paper.tex) has its own
[build and verification instructions](cayley-sign/README.md). Run
`latexmk -pdf paper.tex` in `docs/papers/cayley-sign`. The supporting C and
Python sources stay beside the manuscript for its appendix and source listing.
