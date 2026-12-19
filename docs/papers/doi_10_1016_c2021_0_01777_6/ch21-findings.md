# Chapter 21 findings

The pose uses $(q,d)$ with $d=(0,t)q/2$ and the dual part of
a product is $qd'+dq'$. CayleyKernel supplies the underlying 4D
products. The unit condition gives $q\cdot d=0$. The paired inverse,
point sandwich with the combined conjugate, and homogeneous matrix
composition agree. The real part of the nilpotent parameter is zero
and its square vanishes. The corresponding Cayley–Dickson upper-half
basis unit in 8D squares to $-1$.

For nonzero angle, split translation into perpendicular displacement
and axial travel $\ell$. Eq. 21.15 gives a perpendicular screw-axis
point $r$. The dual-axis coefficient uses the moment $r\times n$.
Evaluating with dual angle $u(\theta+\varepsilon\ell)$ gives the
identity at $u=0$, the target pose at $u=1$, and the same target after
composing the $0.3$ and $0.7$ substeps. A point on the axis travels by
$u\ell n$. Pure translation is checked directly as a nilpotent dual pose.

The supplied Eq. 21.22 displays axial travel inside an ordinary real
angle and uses $r$ in the dual-axis slot. The executable expansion
uses the dual angle and moment specified in Eqs. 21.17–21.19, which
recover the affine endpoint and subdivision identities.
