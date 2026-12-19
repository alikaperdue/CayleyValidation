# Chapter 15 findings

## Profile matrix and adjugates (§§15.1–15.2)

CayleyKernel's quaternion sandwich gives the same rotation as Eq. 15.3
on the projector $A=qq^\mathsf T$. Polarizing the sandwich gives a
symmetric coefficient tensor. Contracting that tensor with the covariance
gives $M(E)$, verified on the nine basis matrices by the identity
$q^\mathsf{T}M(E)q=\operatorname{tr}(R(q)E)$.

The two renderings of Eq. 15.9 in the supplied transcription differ.
The later rendering agrees with all nine coefficient checks. With
$\mathrm{ux}=1$ as the only nonzero entry, the correct diagonal is
$(1,1,-1,-1)$ and $q=e_2$ gives score $-1$. The first rendering gives
score $+1$. With only $\mathrm{wy}=1$, the correct entry $M_{23}=1$
using zero-based indexing, while the first rendering gives zero.

The seven equalities in Eq. 15.4 admit $A=(2I-\mathbf 1\mathbf
1^\mathsf T)/4$. Its trace is one, each listed principal minor
vanishes, and the product of three off-diagonal entries around a
triangle is $-1/64$. A quaternion outer product has a nonnegative
triangle product. This fixture decodes to an orthogonal matrix of
determinant $-1$. Requiring a positive semidefinite, rank-one adjugate
with trace one enforces the quaternion form.

For a simple top eigenvalue, the largest-column rule recovers the rotation
for each of the 14 nonempty proper subsets of zero coordinates.
For the rank-one covariance $\operatorname{diag}(1,0,0)$, the top
eigenvalue is repeated and the entire characteristic adjugate vanishes.
Identity and a half turn about the first axis induce the same match on
that axis.

## Determinant ratios and noisy correction (§§15.3–15.4, §15.6)

Cramer's rule recovers the complete error-free rotation from all three
target rows. The first two rows give the same rotation after completion
by their cross product. The three determinants in Eq. 15.37 reproduce
that cross product divided by the common determinant as in Eq. 15.42.

On the noisy full-cloud fixture, the Bar-Itzhack correction matches the
determinant-corrected SVD projection of the raw determinant-ratio
matrix. The corrected matrix minimizes Frobenius distance to the raw
matrix. The optimum for the observed point-cloud loss uses the
source–target covariance instead and achieves strictly smaller residual.

## Perspective pose (§15.5)

For each ray $\mathbf v=(u,v,1)^\mathsf T$, the LHM residual is the orthogonal
projection of the predicted point onto the plane perpendicular to the
ray. The Z-prime residual is horizontal and equals image reprojection
error times predicted depth. It decomposes orthogonally into the LHM
residual and a component parallel to the ray.

The numeric least-squares system eliminates $q_{00}$ using trace one,
then fits the nine free symmetric coordinates. This solves the linear
problem associated with the chapter's quadratic object-space losses.
Both designs have rank nine and recover the generating rotation in the
error-free fixture. Both leave the orthogonal manifold when image noise
is added. The calculation covers the trace-constrained fit on these
fixtures.

## Octonion extension

For a unit octonion $q=s+u$, the imaginary sandwich fixes $u$. On its
six-dimensional orthogonal complement, alternativity and norm
composition give symmetric part $(2s^2-1)I$. The dense kernel fixture
has precisely this spectrum. A single quarter turn in a coordinate
plane of $SO(7)$ has symmetric spectrum $(0,0,1,1,1,1,1)$, which
cannot be realized by this sandwich family. An orthogonal octonion
decoder therefore covers a restricted class of 7D poses.
