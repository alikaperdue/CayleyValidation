# Visualizing More Quaternions

Andrew J. Hanson, Morgan Kaufmann, 2024 · [Publisher record](https://doi.org/10.1016/C2021-0-01777-6)

The [findings summary](../../visualizing-more-quaternions-findings-summary.md)
connects the results across Chapters 1–30. Select a chapter below for its
coverage, reproduction commands, and saved output. The original chapter
directories retain the recorded evidence at its original paths.

After the [quickstart](../../../README.md#quickstart), run the book’s
[CPU tests](../../../tests/papers/visualizing_more_quaternions/) from the repository root.

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m pytest -m cpu tests/papers/visualizing_more_quaternions/
```

[Chapter 13](ch13.md) also covers the CUDA checks and optional learning experiments.

| Chapter | Computational focus | Results | Tests |
| --- | --- | --- | --- |
| [1](ch01.md) | Hamilton products, rotations, and extensions | [Findings](ch01-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch01.py) · [Extensions](../../../tests/papers/visualizing_more_quaternions/test_ch01_extensions.py) |
| [2](ch02.md) | Product matrices, scalar identities, and slerp | [Findings](ch02-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch02.py) |
| [3](ch03.md) | Complex pairs, reflections, and projective fixed points | [Findings](ch03-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch03.py) |
| [4](ch04.md) | Hemisphere projection and chart transitions | [Findings](ch04-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch04.py) |
| [5](ch05.md) | Rolling-ball tilts and controller commutators | [Findings](ch05-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch05.py) |
| [6](ch06.md) | Uniform rotation sampling and distribution checks | [Findings](ch06-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch06.py) |
| [7](ch07.md) | Planar alignment and line ambiguity | [Findings](ch07-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch07.py) |
| [8](ch08.md) | 3D cloud loss, quartic coefficients, and eigenvectors | [Findings](ch08-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch08.py) |
| [9](ch09.md) | Bar-Itzhack extraction and two-row fits | [Findings](ch09-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch09.py) |
| [10](ch10.md) | Frame alignment and chord objectives | [Findings](ch10-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch10.py) |
| [11](ch11.md) | Composite profiles and endpoint interpolation | [Findings](ch11-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch11.py) |
| [12](ch12.md) | Adjugate charts and noisy rotation extraction | [Findings](ch12-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch12.py) |
| [13](ch13.md) | Rotation-learning controls, alignment oracles, and higher-dimensional certificates | [Findings](ch13-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch13.py) · [CUDA](../../../tests/papers/visualizing_more_quaternions/test_ch13_cuda.py) |
| [14](ch14.md) | Planar point-cloud alignment and pose estimation | [Findings](ch14-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch14.py) |
| [15](ch15.md) | 3D matching and camera pose | [Findings](ch15-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch15.py) |
| [16](ch16.md) | Quaternion protein frame maps | [Findings](ch16-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch16.py) |
| [17](ch17.md) | Euclidean barycentric coordinates and centroids | [Findings](ch17-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch17.py) |
| [18](ch18.md) | Quaternion distances and averaging | [Findings](ch18-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch18.py) |
| [19](ch19.md) | Spherical barycentric and dual coordinates | [Findings](ch19-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch19.py) |
| [20](ch20.md) | 4D point-cloud and frame alignment | [Findings](ch20-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch20.py) |
| [21](ch21.md) | Dual-quaternion poses and screws | [Findings](ch21-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch21.py) |
| [22](ch22.md) | Qubit geometry and gate lifts | [Findings](ch22-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch22.py) |
| [23](ch23.md) | Planar relativity and aberration | [Findings](ch23-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch23.py) |
| [24](ch24.md) | Complex quaternion Lorentz actions | [Findings](ch24-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch24.py) |
| [25](ch25.md) | ADE spherical coordinates | [Findings](ch25-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch25.py) |
| [26](ch26.md) | ADE rotation groups and their lifts | [Findings](ch26-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch26.py) |
| [27](ch27.md) | ADE generator presentations | [Findings](ch27-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch27.py) |
| [28](ch28.md) | Klein invariants and cyclic deformation | [Findings](ch28-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch28.py) |
| [29](ch29.md) | Eguchi–Hanson metric and embedding | [Findings](ch29-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch29.py) |
| [30](ch30.md) | Concluding quaternion identities and doubling checks | [Findings](ch30-findings.md) | [CPU](../../../tests/papers/visualizing_more_quaternions/test_ch30.py) |
