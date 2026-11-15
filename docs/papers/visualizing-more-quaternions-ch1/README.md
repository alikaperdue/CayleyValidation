# Visualizing More Quaternions, Chapter 1

Andrew J. Hanson, “Introduction,” in *Visualizing More Quaternions*, Morgan
Kaufmann, 2024. The companion uses the supplied Chapter 1 transcription
(SHA-256 `56fe451012a08f845017caff42213908786694a9610402a5a810640dbd9c4766`).
The transcription supplies the historical framing and the mathematical claims.
The tests are self-contained.

## Reproduce

Run from the CayleyValidation root in an environment with NumPy, pytest, and
CayleyKernel. See the [repository quickstart](../../../README.md#quickstart).

```sh
CAYLEY_KERNEL_CPU_BACKEND=python python -m pytest -v -m cpu tests/papers/visualizing_more_quaternions_ch1
```

The [test guide](../../../tests/papers/visualizing_more_quaternions_ch1/README.md) lists
the assertions and gives the exact invocation used for the recorded run.
See the [findings](FINDINGS.md) and [pytest output](results/test-output.txt).

## Chapter coverage

| Chapter location | Executable check |
| --- | --- |
| §1.2, Hamilton's fundamental formula | All 16 basis products, all 64 basis triples for associativity, and three copies of complex multiplication. |
| §§1.2–1.3, three-dimensional rotations | Quaternion conjugation against Rodrigues' axis-angle formula, including a tiny angle, a half turn, and a full turn. Composition, inversion, antipodes, and a Pauli matrix representation of unit quaternions. |
| §1.3, dual quaternions | Compose a quarter turn and a translation in both orders. Recover the action on points and check the unit constraint for a translation parallel to the rotation axis. |
| §1.3, complexified quaternions | A signed Lorentz boost along one axis, checked against hyperbolic coordinates and the determinant of the associated Hermitian matrix. |
| §1.3, Clifford algebras, and extensions | Exact octonion left-operator relations, norm composition through 8D, an associativity failure in 8D, alternativity and norm failures in 16D–64D, and a sparse zero-product certificate using 80-bit basis indices. |

For the historical attribution in §1.2, the transcription points to
O. Rodrigues (1840), *Journal de Mathématiques Pures et Appliquées* 5,
380–440, and S. L. Altmann (1989), *Mathematics Magazine* 62(5), 291–308.
The axis-angle comparison checks the algebraic connection.
