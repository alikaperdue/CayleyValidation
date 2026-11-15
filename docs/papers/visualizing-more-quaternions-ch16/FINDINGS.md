# Chapter 16 findings

## Distance and sign choices (§§16.3–16.4, §16.7)

The scalar coordinate of $p\bar q$ equals the quaternion dot product.
For unit quaternions, $2\operatorname{atan2}(\lVert\operatorname{Im}
(p\bar q)\rVert,|\operatorname{Re}(p\bar q)|)$ gives the principal
physical angle and resolves the tiny-angle fixture at $10^{-10}$
radians. SLERP selects the nearer endpoint lift and agrees with a
fractional axis-angle rotation composed by CayleyKernel. Its distance
from the initial frame grows linearly with the interpolation parameter.
At a physical half turn the two lifts are equally close, and the two
midpoint rotations differ by a physical half turn.

The force-close rule recovers a scrambled helix lift once the initial
sign is fixed and adjacent samples have positive dot products. The
analytic quaternions of Eqs. 16.10–16.11 reconstruct Frenet–Serret
columns computed directly from the derivatives. For positive, zero,
and negative pitch, one physical turn ends at the antipode and two
return to the start. Summing the local turning angles over the two
turns gives $4\pi$. The flattened-helix model sampled at exact multiples
of $\pi$ gives two physical frames separated by a half turn and four
points when both quaternion signs are displayed.

## Residue frames and star-squared maps (§16.5)

The synthetic C-alpha and peptide frames use the bond directions and
cross-product order from the chapter. Both are proper orthogonal
frames and transform equivariantly under a global rigid motion. The
quaternion of the moved frame agrees with left composition by the
global rotation. A collinear triplet leaves the normal undefined.

The three separate scaled vertices in Eq. 16.5 distinguish the identity
from $q=(1,1,1,1)/2$. The latter lies $120^\circ$ away in physical
rotation angle, yet its summed projection is also the origin. This
verifies the collision described in §16.5.2. The unscaled rows of the
projection matrix have squared norm $3/2$ and are mutually orthogonal.

## Axial rings and extension (§16.9.3)

For an initial orientation $q$ and fixed world axis $n$, the path
$(\cos(\theta/2)+n\sin(\theta/2))q$ is a great circle on $S^3$.
Its plane has orthonormal spanning vectors $q$ and $nq$. The decoded
rotation keeps the corresponding body axis fixed. Spinning about that
axis on the right gives the same quaternion path.

As an algebraic extension, the suite checks left-product paths
$(\cos t+a\sin t)b$ with pure unit $a$ and unit $b$. The octonion
fixture traces a unit great circle. In 16D, 32D, and 64D a normalized
zero-divisor pair makes $ab=0$. The entire path becomes $b\cos t$,
reaching zero at $\pi/2$ despite a unit-norm multiplier. These are
synthetic frame and algebra fixtures. Empirical PDB and NMR figures
are outside the reproduction scope.
