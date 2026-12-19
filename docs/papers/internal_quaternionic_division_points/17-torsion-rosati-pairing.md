# Rosati adjointness on marked torsion

The symbol order acts on the rank-four regular lattice. Its pairing determinant is $12^4$, giving perfect pairings modulo $5,7,11$. The reduction at $3$ has rank zero in this lattice. CayleyKernel-basis products agreed with exact matrices before reduction and supplied the products $u^\dagger u$.

Matrix identities verified adjointness and simultaneous action on both arguments at all three usable primes. The identity, $i$, and $2+k$ have scalar Rosati multipliers $1,2,10$. The element $3+2i$ has reduced norm $1$ and a nonscalar Rosati product. The element $1+i$ gives $u^\dagger u=3+2i$ and also contradicts a universal reduced-norm multiplier rule. The fixtures are lattice quotients with exact Python integer pairing exponents.

[Milne, Abelian Varieties](https://www.jmilne.org/math/CourseNotes/av.html)

## Reproduce

From the CayleyValidation root with CayleyKernel available on the Python path:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_17_torsion_rosati_pairing
```

See the [suite index](README.md) for setup and [the preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026) for the paper reference.
