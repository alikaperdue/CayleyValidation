# Findings: 2611.20105v1

The returned reports agree with the tested lattice assertions of the paper.
Exact basis-product calculations cover `n=1,...,6` (dimensions 2-64); the
universal claims are checked only where they apply, `n>=2`. The GPU FP32 and
FP64 runs cover `n=1,...,5` and each record 55 compiled calls, comprising
5,962 binary products. Every recorded GPU residual is zero. No disagreement
with a tested printed claim or mathematical formula correction was found.

The larger cases quantify strict inclusions, extend prime nonclosure through
dimension 64, and show that the right-multiplication lattice bridge cannot
in general be moved to the left. These are finite results; they do not prove
an all-dimension theorem. Public evidence and its checksums are in
[results](results/README.md), with the machine-readable [audit](results/audit.json).

## Scope and evidence integrity

The reviewed paper is Zhilina, **arXiv:2611.20105v1**, 22 pages, with PDF SHA-256
`c3e653f4778e6a0b3285e37097a0254aa93147a09af7725468ec9bc6f32b58c8`.
See the [summary](2611.20105v1.md) for definitions and the
[experiment guide](EXPERIMENTS.md) for scales, targets, and controls.

Four saved reports were analyzed, rather than relying on terminal pass lines:

| Evidence | Levels | Seed | Sample vectors per factor | Arithmetic |
| --- | --- | --- | --- | --- |
| [CPU main](results/cpu-main.json) | 1-5 | 261120105 | 4 | Exact integer/rational host calculations |
| [GPU FP64](results/gpu-f64.json) | 1-5 | 261120105 | 4 | Exact host evidence plus compiled device replay |
| [GPU FP32](results/gpu-f32.json) | 1-5 | 261120105 | 4 | Exact host evidence plus compiled device replay |
| [CPU dimension 64](results/cpu-n6.json) | 6 | 261120106 | 2 | Exact integer/rational host calculations |

Each samples four ordered lattice-pair types, with coefficients in `[-3,3]`
and the Cartesian product of the sampled vectors. Exhaustive basis products,
not the samples, determine each full integer product lattice at a fixed level.
All four reports have `state=passed`, no failures, complete level coverage,
and valid input checksums. Their source-provenance dictionaries and host
versions are identical. All exact main-run records, including matrices,
indices, witnesses and sampled coefficients, agree byte-for-value after JSON
parsing between CPU and both GPU reports. Every exact level was additionally
recomputed on CPU during review and matched the saved measurements.

The measured validation checkout was `38a867e33882616c7ac3e7e4bc7f5d7a43654fef`
with uncommitted companion files; the clean kernel checkout was
`1344e4a95ea718171da8edf49e83e87011613adf`. Thus the validation Git revision
alone is insufficient: the per-source hashes in each extract identify the
measured implementation. Available measured source files and documentation
matched their recorded hashes at intake. Documentation was subsequently
updated for these findings; its historical hashes remain unchanged in the
extracts. The post-run audit module and evidence checks are separately added
review tools, not relabeled as measured experiment sources.

The runs used Python 3.12.3, NumPy 2.4.6, SymPy 1.14.0 and CK's Rust CPU
backend. Both GPU runs used an NVIDIA GeForce RTX 5070 Ti, CuPy 14.2.0,
reported runtime code 13020 and driver code 13000. The recorded CPU native
binary and compiled kernel library hashes agree across all four reports.
No GPU experiment was executed by the report reviewer.

## Agreement with printed assertions

Use `P_n=L'_n`. A dot means the integer span of binary products.

- **Theorems 4.5-4.6, pp. 12-13:** for every tested `2<=n<=6`, both formal
  components of `M_n dot M_n` equal those of `M_n=L_n+sqrt(2)P_n`.
  This supports balanced closure and product generation in these dimensions.
- **Theorems 5.2, 5.7, 5.8, pp. 14-17:** all four inclusions hold for
  `2<=n<=6`; `L_n dot L_n=L_n` and `L_n dot P_n=P_n` have index 1.
- **Remark 5.3, p. 14:** all four target inclusions are equalities at `n=2`.
- **Remark 5.9, pp. 17-19:** both designated inclusions are proper at `n=3,4`.
  This checks the product lattices; it does not claim a separate entry-by-entry
  audit of every displayed Hermite matrix.
- **Corollary 5.10, p. 19:** prime nonclosure is reproduced at `1<=n<=4`.
- **Proposition 5.11, pp. 19-20:** both right image equalities hold for
  `1<=n<=6`, with `u=1+e_(2^(n-1))`: `P_n*u=L_n` and `(L_n*u)/2=P_n`.
- **Remark 5.12, p. 20:** `P_3 dot L_3=L_3`, while containment of
  `P_4 dot L_4` in `L_4` fails.

At `n=1`, the controls reproduce nonclosure of `L_1,M_1,P_1`, as described
in Remark 4.1 (p. 10). In particular `z=(1+e_1)/2` gives `z*z=e_1/2`,
and `y=1/2` in `P_1` gives `y*y=1/4`. A passing nonclosure regression
reproduces this obstruction; it does not confirm a closure assertion.
No disputed formula was replaced in order to obtain agreement.

## Strict-inclusion indices and quotient structure

The exact indices below describe the targets specified in Theorem 5.2:

| n | Dimension | `[P_n : P_n dot L_n]` | `[(L_n/2) : P_n dot P_n]` |
| --- | --- | --- | --- |
| 2 | 4 | 1 | 1 |
| 3 | 8 | 16 | 2 |
| 4 | 16 | 16 | 16 |
| 5 | 32 | 512 | 128 |
| 6 | 64 | 65536 | 65536 |

The last two rows extend beyond the paper's displayed examples. The
[audit](results/audit.json) also computes Smith factors from the saved exact
bases. Every nonunit factor is **2**, so these finite quotients are elementary
abelian 2-groups in the tested cases. Their ranks are respectively
`0,4,4,9,16` for the first quotient and `0,1,4,7,16` for the second, in order
`n=2,...,6`. This is stronger information than the indices alone: no observed
quotient requires elements of order 4. It is an exact deduction from these
finite lattice bases, not a conjectured formula for arbitrary `n`.

## Explicit obstructions and extensions

Prime nonclosure persists at `n=5,6`. Exact witnesses occur at the following
zero-based generator pairs of `H'_n`; vectors are the actual rows, not their
stored doubled representations:

| n | Pair `(i,j)` | Nonintegral coordinate of `product * (H'_n)^(-1)` |
| --- | --- | --- |
| 3 | (3,5) | coordinate 1 is 1/2 |
| 4 | (1,14) | coordinate 0 is 3/2 |
| 5 | (15,17) | coordinate 1 is 7/2 |
| 6 | (1,62) | coordinate 0 is 15/2 |

For example, in dimension 8 take
`x=(1+e_1+e_2+e_3)/2`, `y=(1+e_1+e_4+e_5)/2`, both in `P_3`.
Then `x*y=(e_1+e_2+e_5+e_7)/2` has nonintegral coordinates in the `H'_3`
lattice basis. The extract stores the full coordinate witness, not just a
rounded distance to a lattice.

Changing the side of the bridge factor is a separate extension. The measured
left image `u*P_n` equals `L_n` at `n=1,2`, but is not even contained in
`L_n` at any tested `n=3,4,5,6`. Already at `n=3`, use
`x=(1+e_1+e_2+e_3)/2` and `u=1+e_4`. The binary product
`u*x=(1+e_1+e_2+e_3+e_4-e_5-e_6-e_7)/2` has coordinate sum 1 and lies
outside the even-coordinate realization of `L_3`. The right product `x*u`
is the all-positive half-vector and belongs to `L_3`. This obstructs a
left-sided replacement for Proposition 5.11; it does not contradict that
right-sided proposition.

The reverse span `P_n dot L_n` is contained in `L_n` only at `n=3` among
the tested levels 1-6, where equality holds. At `n=4`, take the `H'_4` row
`x=1+e_1` and the last `H_4` row `z=(1+e_1+...+e_15)/2`.
Their product is `e_1+e_3+e_5+e_6+e_9+e_10+e_12+e_15`;
its `H_4` coordinate 1 is `-3/2`, proving nonmembership. This reproduces
Remark 5.12. The saved witnesses also show failure at `n=5,6`.

## Numerical evidence and limitations

Both GPU reports record **55/55** passing replay batches and maximum scaled
residual **0.0**, across 5,962 products each. The audit checks batch labels,
dimensions, Cartesian batch sizes, call count, the recorded tolerance formula,
and equality of exact host evidence. This is machine-readable device evidence,
not merely the supplied terminal's pass/fail output.

GPU work consists of compiled binary multiplication of scaled integer lattice
vectors. Lattice construction, random coefficients, exact reference products,
formal balanced components, Hermite/Smith forms, membership, determinants and
residual evaluation are host calculations. Exact lattice conclusions therefore
come from the host certificates; device replay establishes numerical agreement
for the recorded finite inputs and binary precisions. These bounded dyadic
inputs can be represented exactly. Zero residual does not imply stability for
arbitrary coefficients, irrational arithmetic, other devices, or larger levels.
The GPU dimension-64 case and optional second-seed scan were not supplied and
are not needed for the conclusions above.

The earlier FP32 JSON-scalar serialization failure was a reporting defect,
not a mathematical counterexample or a failed device multiplication. The four
reviewed reports all identify the repaired sources. The original crashed run
and its earlier bytes are not available among these four directories; its
terminal trace is historical debugging evidence only and is not published as
scientific data. The optional PDF argument was not used, so the reports retain
the reviewed PDF hash rather than independently hashing a run-local PDF.

No computation here proves the universal statements for all levels, audits
every induction step, settles packing optimality, or checks Tables 1-2 in
full. General quotient-rank formulas, behavior for `n>=7`, and a general
criterion for the left-bridge obstruction remain optional future work.
No further tests are required to support the finite findings reported here.
