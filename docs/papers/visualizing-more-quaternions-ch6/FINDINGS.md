# Chapter 6 findings

## Uniform sphere probes

For a uniform sphere in ambient dimension $d$, the coordinate
density is proportional to $(1-x^2)^{(d-3)/2}$ on $[-1,1]$.
Quadrature after $x=cos	heta$ recovers the fourth moment
$3/[d(d+2)]$ for $d=2,3,4,8$ without an endpoint singularity.

With 24,000 samples per fixed-seed fixture, the Shoemake and
normalized Gaussian samples agree with the $S^3$ coordinate
fourth moment $1/8$. Normalized cube samples have nearly the
same second moments but a smaller fourth moment. Left
multiplication by a fixed unit quaternion preserves norm and
the sampled fourth moment within the stated tolerance for both
uniform constructions. The statistical tests use moment
checks on finite fixtures. The ZYZ test independently
multiplies three ordinary rotation matrices in the same order
as the kernel multiplies their lifts.
