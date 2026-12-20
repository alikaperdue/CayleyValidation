# Findings for cd-pruned-walsh

**The reconstruction reproduced all five rows of the operation table.**
Both shell schedules and all four tested radices agreed coordinate by
coordinate with the trusted products on the basis and dense integer cases.
The most important qualification concerns precision. In a separate
cancellation experiment, both binary32 shell schedules reversed the sign
of 27 small imaginary coordinates while passing every batch tolerance.

[Reviewed measurements](results/reviewed-v1/evidence.json) ·
[SHA-256 manifest](results/reviewed-v1/SHA256SUMS) ·
[Reproduction guide](EXPERIMENTS.md) · [Manuscript summary](cd-pruned-walsh.md)

## What the four runs establish

Each of the four checksummed JSON reports contained the complete ordered plan
of 42 cases and no failures. Pair 01 used seed 20261201 with three samples per
random family and size. Pair 02 used 20261202 with twelve. The comparisons
below count each input once across backends and count the deterministic basis
table once across seeds.

All 44 paired product batches had matching input and binary64 reference
hashes. Removing the extra binary32 GPU comparisons left identical measurement
records within each pair. CPU replay reproduced the saved product measurements
for both seeds. The GPU evidence comes from the submitted device runs. The
host executed the proposed circuits in all four runs. Changing the reference
backend gives a second comparison for the same host code.

All runs recorded the same source hashes, Python 3.14.3, NumPy 2.5.5 and
CayleyKernel 0.3.0. The CPU backend was Python. Both GPU runs used CuPy
14.2.0 and the same compiled library hash and ABI 5. The library hash matched
the reviewed binary. The validation revision identifies the base checkout.
The measured Python file hashes identify the added companion code. The
[public extract](results/reviewed-v1/evidence.json) retains both source
identities and the four original report hashes. The manuscript hash was
checked separately against the [reviewed version](cd-pruned-walsh.md).

## Arithmetic counts on pages 1 and 4

The symbolic run used the same operations as the numerical shell implementation.
Each entry below is an operation count. The baseline evaluates the expression
on page 4 attributed to Lemley. The saving uses the eight-point column.

| Dimension | Baseline | Ordinary | Eight-point | Saving |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 3,468 | 3,121 | 3,044 | 12.23% |
| 256 | 21,432 | 17,563 | 17,102 | 20.20% |
| 1,024 | 116,328 | 90,325 | 88,256 | 24.13% |
| 4,096 | 588,072 | 441,295 | 428,474 | 27.14% |
| 16,384 | 2,843,688 | 2,084,809 | 2,016,692 | 29.08% |

At 1,024 the eight-point circuit traded 2,470 fewer additions or subtractions
for 401 more fixed scalings, saving 2,069 gates over ordinary butterflies.
Both used 24,568 variable products. Across all 13 powers of two from 4 to
16,384, both variable counts equaled $(9/4)N\log_2 N+(3/2)N-8$.

**A finite crossover.** At 16, the first size in the baseline formula's
domain, both schedules cost 451 versus 417. At 32 they cost 1,236 and
1,203 versus 1,274 and remained cheaper at all larger sampled powers.
This rules out a saving at every eligible size. The manuscript's printed
table starts at 64, so the crossover agrees with its stated scope.
The [layer-selection rule](EXPERIMENTS.md#reconstructing-the-arithmetic)
is an inference from the cost model. Matching totals do not uniquely
identify the author's schedule.

## Products and signs on pages 1–4 and 7

- At powers of two from 1 through 32, all six implementations returned
  zero maximum absolute residual on 1,365 ordered basis pairs. The page 2
  comparator sign formula also matched all 1,188 distinct nonzero pairs.
- Both shell schedules matched 180 dense integer pairs across 12 sizes
  through 2,048. The final size exercised restoration of a scaled smaller
  input shell. Each of radices 4, 8, 16 and 32 matched the 150 dense pairs
  through 512. The manuscript reports whole-product tests through 1,024
  for shells and 256 for radices 4, 8 and 16.
- Disabling the repeated-index terms on page 2 changed exactly 6, 18,
  42 and 90 entries at sizes 4, 8, 16 and 32. At size 4, the deliberately
  incomplete product of $e_1$ and $e_2$ returned zero in coordinate 3
  instead of $+1$. A passing negative control means it detected that
  omission. The printed formula includes the terms.

## Radix audit on pages 5–7

For $k=2$ through 8, the weighted wedge matrices matched all 19,086,576
ordered coefficients and decoding gave the identity on nonzero coordinates.
Every required row occurred up to sign at its stated stage. The number of
distinct tapped wires reached $B/2$ at each nonfinal stage and $B$ at the
last. Thus merely deduplicating these taps cannot lower this particular
count on the sampled radices.

At $k=8$, the 576 wedges and 1,152 distinct stage taps yield 8.90625 in
the shared leading-cost calculation, as stated on page 7. The coefficient
and tap checks extend the reported range by two bits. They cover local
blocks through 256. Whole-product recursion used radices only through 32
and evaluated the channels separately using dense maps. These measurements
do not give a finite cost for a fully shared radix implementation.

## A passing tolerance can hide a sign reversal

The new stress case used $y=\bar x+2^{-12}e_1$. The scalar part dominates,
so an absolute threshold scaled by the product of input norms is permissive
for small components. Across 60 input pairs the two shell schedules had
identical binary32 output hashes per batch. Both matched the binary64
references exactly when evaluated in binary64.

| Dimension | Largest binary32 absolute error | Largest imaginary error | Reversed signs | Largest gap to GPU binary32 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 5.424e-6 | 7.898e-7 | 0 | 1.177e-6 |
| 256 | 8.023e-5 | 1.103e-6 | 2 | 5.566e-6 |
| 1,024 | 5.177e-4 | 1.801e-6 | 10 | 2.824e-5 |
| 2,048 | 1.682e-3 | 3.281e-6 | 15 | 7.034e-5 |

The first three data columns use the binary64 reference. Each maximum is
taken over the two seeds. The final column compares the host circuits with
the separately rounded device product. The largest overall error in each
batch occurred in the scalar coordinate. Among 50,820 imaginary coordinates,
27 had opposite signs and no nonzero target became zero.

**An exact example.** At seed 20261202, dimension 256, sample 5, coordinate
140 (zero-based), the correct coefficient is $+2^{-23}$. Both binary32
schedules returned $-2^{-23}$. The absolute error $2^{-22}$ is far below
the batch threshold of about 0.00289. This is a counterexample to inferring
coordinatewise sign accuracy from the tolerance. Page 1 treats numerical
stability as a separate issue.

The original reports give flip counts and output hashes. The
[review script](../../../tests/papers/internal_cd_pruned_walsh/review.py)
located the individual flips by replaying both schedules and requiring matching
hashes. For each affected coordinate $k$, it also computed the exact numerator

$$
\sum_i \operatorname{twist}(i,i\oplus k)\,(4096x_i)\,(4096y_{i\oplus k})
$$

with integer arithmetic and trusted basis signs. Divide by $2^{24}$.
The extract labels these derived witnesses separately as
`replayed_sign_reversals`. The signed numerators verify all 27 targets.

## Limits and open questions

No printed formula tested here required correction. The stress family and
the omitted-term control answer narrower questions. The observed equality
of the two binary32 schedules may depend on the dyadic input grid and
cancellation pattern. General floating-point inputs could separate them.
The experiments do not settle worst-case stability, parallel depth, execution
time, optimality or asymptotic bounds. In particular the hypothetical faster
Walsh substitution and the growing-radix limit remain analytical arguments.
