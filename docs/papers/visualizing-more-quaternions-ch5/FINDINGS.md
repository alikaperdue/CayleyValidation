# Chapter 5 findings

## Drag and closed loops

For a nonzero planar drag of length $r$, the quaternion rotates
by $operatorname{atan2}(r,R)$ about the perpendicular tangent axis.
Its matrix agrees with Eq. 5.4 in the plane of motion and the
hidden axis. A zero drag gives the identity. In 4D, the scalar-last
matrix in Eq. 5.5 is recovered from $xmapsto qxq$ with the same-sign
left and right multipliers and a transported imaginary direction.

For the explicitly ordered loop $ABA^{-1}B^{-1}$, with $A,B$
positive tilts towards the first two visible axes, the leading
generator takes the first visible axis toward the second. The
finite loop remains orthogonal, and subtracting the predicted
quadratic term leaves an error that decreases by about eight
under step halving. This verifies the Lie-bracket interpretation
of §5.3 in 3D, 4D, 8D, and 16D. The higher-dimensional loop uses
ordinary Euclidean plane matrices.
