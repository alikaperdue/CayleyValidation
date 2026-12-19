# Chapter 28 findings

The conjugate spin matrix acts on homogeneous pairs and its
composition agrees with the CayleyKernel product. Stereographic
projection matches the spatial sandwich, including finite,
zero, and infinite projective coordinates. The homogeneous sign
of a spinor leaves its sphere point unchanged.

The degree-$n$ cyclic powers change sign under a primitive binary
lift. Squaring each yields invariant coordinates with $XY=Z^{2n}$,
while the displayed degree-$n$ relation still holds algebraically.
For the dihedral formulas with $n=k-2$, the displayed $X,Y$ acquire
a factor $(-1)^n$ under the flip. Placing that parity in the sum and
difference of the powers gives invariant generators for both parities,
with relation $X^2-ZY^2+(-1)^n Z^{n+1}=0$. Both generator actions
are checked.

The tetrahedral relation is checked on homogeneous complex pairs.
The octahedral and icosahedral relations are checked coefficientwise
with Python integer polynomial arithmetic after setting $z_2=1$.
Homogeneity recovers every bivariate coefficient. For octahedral
generators the checks also verify invariance of $X^2,Y,Z^2$ on a
complex probe. The tests cover the standard icosahedral relation
and the cyclic affine deformation. Splitting the roots of $P(z)$
in $xy=P(z)$ removes affine critical points because a critical point
on the surface would require $x=y=P=P'=0$.
