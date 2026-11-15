# Chapter 14 findings

## Planar point-cloud alignment (§14.1)

Write $E=XU^\mathsf{T}$, $a=\operatorname{tr}E$, and $b=E_{01}-E_{10}$.
The profile in Eq. 14.14 has eigenvalues $\pm\sqrt{a^2+b^2}$.
When the top eigenvalue is simple, the trace-normalized, sign-adjusted
adjugate is a rank-one projector. Its largest column works even at
the identity and half-turn endpoints, where one column vanishes.
Squaring the extracted unit element with CayleyKernel and multiplying
by the two planar basis vectors recovers the rotation in Eq. 14.21.
The independent proper-SVD solution agrees on exact and noisy fixtures.

Equation 14.23 keeps the scaled-rotation structure while relaxing its
norm. Equation 14.26 fits all four matrix entries by Cramer's rule.
The two estimates coincide for the full-rank error-free fixtures and
differ on the noisy anisotropic cloud. The free fit attains lower
residual at the expense of the rotation constraint. Frobenius projection
of the structured estimate recovers the exact rotation-constrained
optimum for the noisy fixture. If $a=b=0$, the objective is flat over
all angles and the adjugate vanishes. The test exhibits this degeneracy
using an isotropic source and a reflected target.

## Orthographic pose (§14.2)

The first row of Eq. 14.35 is a two-coefficient linear regression.
Normalizing it and completing it by the perpendicular row gives the
generating rotation for the error-free fixture. On the anisotropic
cloud with unconstrained fitted row $(0.4,0.6)$, the normalized row has a
nonzero derivative of the projected least-squares loss. Taking a small
step in the downhill direction reduces that loss even though the
initial normalized completion was already in $SO(2)$.

## Perspective pose (§14.3)

For each measured ray $(u,1)$, Eqs. 14.42–14.47 split the horizontal
residual into perpendicular and radial parts. Their squared lengths are
the horizontal squared residual multiplied by $1/(1+u^2)$ and
$u^2/(1+u^2)$, respectively. The tests reconstruct both parts directly
from the ray projection and check orthogonality point by point.

Writing the signed horizontal residual as
$a\cos\theta+b\sin\theta-c u$, the substitution $t=\tan(\theta/2)$
gives a quadratic numerator over $1+t^2$. In the derivative, the cubic
terms of $N'(1+t^2)-2tN$ cancel, giving a stationary polynomial of
degree at most four. The numerical check evaluates the real roots and
the omitted angle $\pi$, with a 4097-angle grid as an independent
comparison. All three weighted losses recover the generating angle
$-0.65$ radians in the exact fixture. With noise, each fitted angle
shifts and achieves a loss no greater than the generating angle.

The supplied transcription lists $a_4=\mathrm{uxy2}$ in Eq. 14.49.
Squaring Eq. 14.45 gives $a_4=\mathrm{uyx2}$, in agreement with
Eq. 14.51. For one point with $(x,y,u)=(2,1,1/2)$, the squared
$\alpha$ coefficient is $9/4$, while $(ux+y)^2=4$.

## Extension through 64 dimensions

For the standard imaginary basis unit $e_1$, the left operator $J=L_{e_1}$
satisfies $J^2=-I$ and $J^\mathsf T=-J$ on every tested basis through
64D. Thus $\cos\theta I+\sin\theta J$ is orthogonal. Each XOR pair
$(i,i\mathbin{\oplus}1)$ gives a signed two-coordinate basis where the
block matches the Chapter 14 planar decoder. This gives an exact
restricted rotation family even beyond the norm-composition algebras.
