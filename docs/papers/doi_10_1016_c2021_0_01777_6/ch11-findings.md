# Chapter 11 findings

## Profile interpolation

The combined score of Eq. 11.2 is computed from two $4	imes4$
profiles since both terms act on the same quaternion. Each
is normalized by its leading eigenvalue. The largest
eigenvalue is bounded by $(1-t)+tsigma$ by the Rayleigh
quotient. The exact endpoint optima attain the bound. The
interior samples for $sigma>0$ lie strictly below it because
the two profiles have different, simple top eigenspaces.
The zero-weight corner $t=1,sigma=0$ leaves every rotation
optimal.

At each tested weight, the combined eigenvector agrees
with proper SVD on the weighted sum of the normalized
covariances. In the anisotropic fixture at $t=0.38$, the
slerp between the pure point and pure frame lifts loses
more than $10^{-3}$ in objective value. The optimal lift's
component perpendicular to their plane has norm above
$10^{-2}$. This gives a reproducible sideways warp and
bounds the accuracy of endpoint slerp for this fixture.
