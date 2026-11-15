# Recorded results

- [Python CPU report](python/results.json) and [test log](python/test-output.txt)
- [Rust CPU report](rust/results.json) and [test log](rust/test-output.txt)
- [Learning results](learning-summary.json), with final held-out metrics
  for nine single-seed CPU runs. The CLI writes the full checkpoint history.
  The summary keeps each run’s arguments, software versions, source hashes,
  final metrics, and full-history equality checks where applicable.

The deterministic runs each passed 14 tests. The CUDA parity tests were
collected separately and all six skipped because no CUDA device was visible.

## Rotation reconstruction

The full-sphere and scalar-positive hemisphere histories were exactly equal
for all rotation-matrix-supervised heads in the paired 2D and 3D runs.
The directly supervised signed quaternion head did respond to relabeling.
These results distinguish the effect of ambiguous labels from the
difficulty of fitting rotations with a continuous quaternion head.

Selected 3D results after 5,000 steps, evaluated on the same 1,024 full-domain
rotations. The Frobenius column is the mean squared matrix error after
projection to a proper rotation. The angular maximum is over the held-out
sample.

| Head and training domain | Frobenius error squared | Maximum angle |
| --- | ---: | ---: |
| Matrix, full | 0.000327 | 1.82° |
| R6 with Gram–Schmidt, full | 0.000950 | 2.85° |
| Adjugate with rotation loss, full | 0.000360 | 2.02° |
| Projector loss, full | 0.000410 | 2.20° |
| Quaternion with rotation loss, full | 0.07337 | 157.18° |
| Direct quaternion labels, full | 5.28693 | 179.98° |
| Direct quaternion labels, hemisphere | 0.01151 | 31.51° |

The positive-sector quaternion run reached 0.000206 on the positive-sector
holdout and 1.68280 on the full holdout. The full-domain quaternion head
achieved a low error on many rotations while retaining a large tail. The
float64 replay retained this pattern, with a sampled maximum of 156.54°.
Scaling the projector loss by four left its held-out error at roughly
0.000410. These comparisons are for one seed and the reported step budget.

## Cloud alignment and octonions

On the 10,000-step noise-free full-domain cloud run, the adjugate and
direct-projector heads achieved projected rotation errors of 0.01006 and
0.01042 respectively. This run did not reproduce an order-of-magnitude
projector advantage on the shared metric.

For the 5,000-step noisy quaternion runs, the generating-rotation target
had lower observed excess SSE in this setup. This measures the trained
network at a fixed budget. The deterministic optimal solver still
minimizes the observed SSE sample by sample.

| Quaternion objective | Error against generating rotation squared | Excess observed SSE |
| --- | ---: | ---: |
| Generating rotation | 0.19865 | 1.77752 |
| Least-squares optimal rotation | 0.29254 | 2.77917 |
| Direct observed objective | 0.31439 | 2.69660 |

On the 7D data generated inside the octonion sandwich family, the
full-domain projector head reached 0.01033 and the quaternion head reached
0.58068 after 3,000 steps. The separate deterministic out-of-family
fixture shows an SSE gap of exactly 16, even with an optimal restricted
solver. The learning data here are generated within the restricted family.
