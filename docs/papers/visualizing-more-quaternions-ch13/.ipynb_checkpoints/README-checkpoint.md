# Visualizing More Quaternions, Chapter 13

Andrew J. Hanson, “Quaternion-related machine learning,” in *Visualizing More
Quaternions*, Morgan Kaufmann, 2024. The publisher lists print ISBN
978-0-323-99202-2 and book DOI 10.1016/C2021-0-01777-6.
[Publisher record](https://doi.org/10.1016/C2021-0-01777-6)

The companion uses CayleyKernel multiplication to construct rotation decoders
and NumPy SVD as an independent alignment oracle. The local chapter
transcription can be hashed for provenance. The tests need only the equations
and fixtures included here.

## Reproduce

Run from the CayleyValidation root after the
[repository quickstart](../../../README.md#quickstart).

```sh
suite=tests/papers/visualizing_more_quaternions_ch13
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -q -m cpu "$suite"
CAYLEY_KERNEL_CPU_BACKEND=rust python -m pytest -q -m cpu "$suite"
python -m pytest -q --require-gpu "$suite/test_cuda.py"
```

The second command uses the optional CayleyKernel Rust extension. The third
requires CuPy, a CUDA device, and the compiled CUDA/C++ kernel. It replays
float32 and float64 sandwiches in algebra dimensions 4, 8, and 16 against the
CPU product, including the singular sedenion example.

The CPU report runner can also run with NumPy and CayleyKernel alone. Use a
fresh output directory. `--chapter` optionally records the SHA-256 of a local
copy of the chapter.

```sh
python -m tests.papers.visualizing_more_quaternions_ch13.run \
  --output validation-output/ch13-cpu
```

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §§13.3–13.5, half-angle and quaternion outputs | Closed 2D and 3D rotation loops lift to paths with opposite endpoints. Antipodal relabeling gives identical matrix batches. Paired signed labels have conditional squared loss $1+\lVert\hat q\rVert^2$. |
| §13.3.1, Eqs. 13.8 and 13.13–13.15 | The CayleyKernel sandwich agrees with the chapter’s component formula. Projector decoding is sign-invariant. The raw linear decoder has a trace null direction and eigenvector extraction is sensitive at a top-eigenvalue tie. |
| §13.3.1, Eqs. 13.11–13.12 | Raw cross-product completion can return a nonrotation. Gram–Schmidt recovers orthonormal rows for the tested independent row pairs. |
| §§13.1, 13.6–13.7, Eq. 13.3 | A quaternion eigensolver matches determinant-corrected SVD on noisy and reflection cases. Rank-one cases use objective values and eigengaps. Shared orthogonal mixing preserves covariance, and a small noise witness crosses a positive-chart boundary. |
| Extensions | Full 4D rotation and alignment, restricted 7D octonion alignment, exact norm-composition coefficients, and singular sedenion sandwiches in dimensions 16 and 32. |

## Learning experiments

The optional runner needs PyTorch. It follows the chapter’s 128-wide
four-linear-layer design with LeakyReLU, Adam, and fresh batches. CayleyKernel
constructs the decoder coefficients once. PyTorch differentiates tensor
contractions against those coefficients. The runner is a controlled
reimplementation of the chapter’s experiments with its own optimizer,
initializations, and metric normalization.

```sh
runner=tests.papers.visualizing_more_quaternions_ch13.train
python -m "$runner" --dimension 2 --heads quaternion matrix \
  --domains full hemisphere positive --output validation-output/ch13-2d.json
python -m "$runner" --heads quaternion matrix r6 euler adjugate projector signed canonical \
  --domains full hemisphere positive --output validation-output/ch13-3d.json
python -m "$runner" --task cloud --steps 10000 --heads quaternion matrix adjugate projector \
  --output validation-output/ch13-cloud.json
python -m "$runner" --dimension 7 --steps 3000 --heads quaternion projector \
  --output validation-output/ch13-octonion.json
```

The quaternion head normalizes its output and uses decoded rotation loss.
`signed` and `canonical` instead supervise quaternion coordinates. `adjugate`
and `projector` share the same packed symmetric output. The first trains
through the decoded matrix. The second trains against $qq^\mathsf{T}$ with
full Frobenius weighting. `--projector-scale 4` controls for the scale of
the exact loss identity on rank-one unit projectors. The R6 head uses
Gram–Schmidt before cross-product completion.

Every run evaluates fixed full-domain and positive-orthant held-out sets.
It records raw matrix error, orthogonality and determinant errors, and
rotation error after projection to $SO(d)$. The 2D and 3D reports also
include angular error and the subset with target angles above 170 degrees.
A finite held-out sample can miss the worst error along a seam.

For noisy cloud comparisons, rerun the same quaternion model and seed with
`--task cloud --noise .2 --domains full --heads quaternion` and each of
`--target init`, `--target optimal`, and `--target observed`. Compare
generating-rotation error and excess observed SSE against Procrustes.
Use distinct output paths. `--dtype float64` replays the same sampling and
initialization at higher arithmetic precision. The optimizer horizon and
learning rate can be varied with `--steps` and `--lr`.

See [findings and derivations](FINDINGS.md) and [recorded CPU results](results/).
