# Chapter 9 findings

## Matrix and projected fits

The profile $K$ is derived from $operatorname{tr}(RQ^mathsf T)$.
The largest cofactor column matches the determinant-corrected
SVD fit for exact, noisy, and improper target matrices.
The actual objective is squared Frobenius distance, with
constant term $3+lVert Q
Vert_F^2$ for arbitrary measured $Q$.
For an exact rotation, $(K+I)/4$ is its trace-one quaternion
projector.

For a two-row target, the kernel-derived profile reproduces
Eq. 9.24. If the two singular values are $s_1ge s_2$, the
spectrum is ${pm(s_1+s_2),pm(s_1-s_2)}$. The optimal rows
are the rectangular polar factor. For independent measured
rows, adding their cross product and projecting to $SO(3)$
gives that same factor, because the added row is perpendicular
to the first two and points along their positive normal. The
tests verify both paths on exact and noisy data. With rank
one, the top eigenvalue is double, the characteristic
adjugate vanishes, and different rotations attain the same fit.
