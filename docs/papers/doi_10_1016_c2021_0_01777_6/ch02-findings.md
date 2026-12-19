# Chapter 2 findings

## Products and adjoints

The left and right matrices differ by transposing the skew-symmetric
imaginary block. Their actions on mixed-sign operands agree exactly
with CayleyKernel. For the tested quaternion, the left matrix
commutes with its right counterpart and its Gram matrix is
$lVert q
Vert^2 I$.

Equation 2.12 identifies the Euclidean adjoints of left and right
multiplication with multiplication by the conjugate on the same
side. The two adjoint identities, conjugation reversal, and
$qar q=lVert q
Vert^2$ all pass on bounded integer fixtures
in dimensions 4, 8, 16, 32, and 64.

## Axis transport and slerp

Conjugating a $z$-axis rotor by a tilt changes the axis to the tilted
$z$ direction. The sandwich retains the scalar coordinate and fixes
the transported axis, including the identity and half-turn cases.
The sine blend matches $q(ar q p)^t$ for both short and long
signed arcs. This is interpolation on $S^3$ with the supplied endpoint
signs. The tiny-angle complete-circle extrapolation has a wider
absolute tolerance because direct sine coefficients nearly cancel.
