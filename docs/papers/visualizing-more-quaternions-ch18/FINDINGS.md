# Chapter 18 findings

For unit inputs the scalar part of $q\bar p$ is $q\cdot p$.
The signed chord has squared length $2(1-q\cdot p)$ and the dropped
perpendicular has squared length $1-(q\cdot p)^2$. The relative
rotation gives $\lVert R(q)-R(p)\rVert_F^2=8[1-(q\cdot p)^2]$.
The antipodal fixture has signed chord length two and zero rotation loss.
The scalar and perpendicular identities also pass on 8D–64D fixtures.

For positive weights, the kernel-derived profile of the summed rotation
matrix is $4\sum_k w_k p_kp_k^\mathsf T-(\sum_k w_k)I$. Its maximizing
eigenvector gives the same rotation as the independent proper-SVD
projection. Sign flips preserve the scatter matrix exactly in the fixture.
With two orthogonal equally weighted quaternions, the largest eigenvalue is
repeated and the choice of maximizing quaternion is nonunique.

For coaxial angles $0,0,1.8$ radians the Frobenius fit has angle
$\arg(2+e^{1.8i})$. The angle $0.6$ radians achieves a strictly lower
squared principal geodesic loss, proving that the Frobenius fit can miss
the geodesic optimum. Eq. 18.15 in the local transcription shows a linear
sum of relative scalars. The trace objective in Eqs. 18.16–18.20 gives
the sum of their **squares** up to rescaling and an additive constant.
