# Findings: awaiting returned results

**Stage 1 prepared. Awaiting the user's CPU and GPU campaign reports.**
No GPU experiment has been run during preparation. Implementation checks
are recorded in [VERIFICATION.md](VERIFICATION.md), not treated as campaign
findings. No public experimental evidence has been curated yet.

The [summary](hal-01552462v1.md) records the printed claims and deductions
from reading the paper. The [guide](EXPERIMENTS.md) separates the signed
outer-product reconstruction, bounded-table extension, exact discrepancy
regressions and resource-count models. A passing discrepancy regression
reproduces a counterexample or correction; it does not confirm the printed
claim.

## Analysis to complete from returned reports

Verify completeness, report checksums, paper/source identities, parameters,
input digests, product counts and strict GPU execution. Compare numerical
residuals and tolerances as well as pass flags; keep failed/incomplete runs.
Review dense count identities, sparse extensions above dimension 15,
cutoff independence, rounding controls, Eqs.(6)-(12), grade-selection
occupancy, and the Table 2 numerical ratio separately.

Publish only reviewed evidence or sanitized extracts with hashes and
reproduction parameters, linked here. Keep raw reports unchanged in the
ignored output tree. Complete the index status and move the reviewed PDF
from the incoming collection to the completed collection after Stage 2.

## Limits that remain regardless of pass flags

The suite does not reproduce the authors' Gaalop plugin, automaton
optimization, JVM profiling, conformal nonorthogonal Clifford products, or
9x/30x performance claims. High-dimensional sparse success would not establish
dense feasibility at those dimensions. The grade heuristic is workload and
basis dependent. Finite numeric cases cannot prove a general mathematical
statement. Grade/count deductions must be labeled separately from measured
algorithm agreement.
