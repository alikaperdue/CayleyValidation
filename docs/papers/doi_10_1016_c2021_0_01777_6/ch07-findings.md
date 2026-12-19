# Chapter 7 findings

## Planar matching and line ambiguity

With $E=XU^mathsf T$, $C=operatorname{tr}E$ and
$S=E_{01}-E_{10}$, the optimum score is $lambda=sqrt{C^2+S^2}$.
The sign-adjusted characteristic adjugate is $M+lambda I$.
Its largest column gives a half-angle lift even at the identity
and half-turn endpoints where one column vanishes. Kernel
squaring gives Eq. 7.14 and agrees with proper SVD on the exact
and noisy fixtures. The fitted squared error is the sum of
the squared cloud norms minus $2lambda$.

An isotropic source with a reflected target gives a flat profile,
so every angle attains the same score. In the 3D line example,
the axis-angle construction maps the source direction to the
target direction. Subsequent twists about the target direction
keep every point on the aligned line fixed while changing the
full rotation matrix.
