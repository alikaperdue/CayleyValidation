# Chapter 12 findings

## Complementary adjugate charts

For a planar rotation, let $K$ have rows $(c,s)$ and $(s,-c)$,
and set $\chi=K-I_2$. Equation 12.13 gives
$\chi\operatorname{adj}(\chi)=\det(\chi)I_2=0$.
Here $-\operatorname{adj}(\chi)=I_2+K$ has rank one and trace two.
Every nonzero column is an eigenvector of $K$ with eigenvalue one.
At $c=\pm1$, one column vanishes. Normalizing the surviving
column and squaring the resulting planar lift gives $(c,s)$.

In 3D the homogeneous profile identity is
$K=4qq^\mathsf{T}-I$ for a pure rotation. Its shifted projector
has maximum diagonal at least $1/4$, so the corresponding
column norm is at least $1/2$. The tests include every
one-, two-, and three-zero pattern plus the all-nonzero
equal-magnitude bound. The two neighboring chart columns
agree on the decoded rotation, and their preferred signed
lifts can switch sign at the boundary. This scaling uses
$(K+I)/4$ for the unnormalized trace profile. The axis-angle
matrix on the right side of supplied Eq. 12.42 agrees with
that projector.

On the noisy fixture, $(K+I)/4$ ceases to be a projector.
The trace-normalized characteristic adjugate at the true
top eigenvalue remains rank one. Its column recovers the
proper-SVD projection.
