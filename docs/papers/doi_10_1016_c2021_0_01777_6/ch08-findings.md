# Chapter 8 findings

## Loss and characteristic polynomial

Building $B$ directly from the kernel linear maps
$qmapsto q(0,x_k)-(0,u_k)q$ gives
$B=(sum_klVert x_k
Vert^2+lVert u_k
Vert^2)I-2M(E)$.
The bottom eigenvalue is therefore the direct squared
alignment loss. The top eigenvector of $M(E)$ agrees with
proper SVD for exact, noisy, and reflected clouds. The
reflected full-rank cloud retains a positive residual.

The profile quartic coefficients agree with Eq. 8.13 and
recover the numeric spectrum. The signed sums of singular
values reproduce the four roots for positive, zero, and
negative determinant cases. The sign multiplies the smallest
singular value. Rotating the target covariance preserves
the spectrum on the fixtures. For a simple top eigenvalue,
the minor-eigenvalue formula recovers all four squared
components, and the largest characteristic adjugate column
recovers the complete rotation.
