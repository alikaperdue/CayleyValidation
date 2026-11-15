# Findings and derivations

## Rotation labels and decoder constraints

For unit $q$, the map $q\mapsto R(q)$ has fibers $\{q,-q\}$.
A 2π rotation loop around a fixed axis lifts to a path ending at the
antipode of its starting quaternion. Uniqueness of path lifting rules
out a global continuous selector. The strict scalar-positive chart
excludes half-turns. The all-positive orthant and its antipode together
have $1/8$ of the spherical measure, which is also the Haar measure of
their rotation image.

For a continuous, everywhere-nonzero quaternion head on $SO(3)$,
normalization and decoding give a map that factors through $S^3$.
Its induced map on the fundamental group is trivial. If every decoded
error were below π, the shortest relative rotation would interpolate
continuously to the identity map on $SO(3)$, which induces the identity
on that group. Hence the worst-case decoded error is π. This argument
bounds the maximum error. Sampled training loss and mean held-out error
depend on the model and distribution.

The linear map in Eq. 13.15 annihilates $I_4$. Consequently
$qq^\mathsf{T}+tI_4$ has the same decoded matrix for every $t$. Rotation
loss alone leaves this trace direction free. For valid unit projectors
$P=pp^\mathsf{T}$ and $Q=qq^\mathsf{T}$, the exact identity
$\|R(P)-R(Q)\|_F^2=4\|P-Q\|_F^2$ follows from
$\|P-Q\|_F^2=2[1-(p^\mathsf{T}q)^2]$ and the quaternion half-angle
formula. Full Frobenius loss counts each packed off-diagonal entry twice.
The scaling identity applies on the unit-projector manifold, whereas
the two trained symmetric heads can leave that manifold.

## Matched-cloud alignment

With centered point columns, $E=XU^\mathsf{T}$ and
$$
\|RX-U\|_F^2=\|X\|_F^2+\|U\|_F^2-2\operatorname{tr}(RE).
$$
The covariance determines the set of optimal rotations, while the cloud
norms also enter the absolute residual. The Rayleigh quotient of the
quadratic decoder contracted with $E^\mathsf{T}$ yields the quaternion
optimum. A top-eigenvalue tie can admit multiple optima even with noiseless
data. Near a tie, a small covariance perturbation can cause a large change
in the returned rotation. A small noise witness also takes a generating
quaternion inside the positive chart to an optimum outside it.

## Higher-dimensional extensions

**Full $SO(4)$.** The unit pair $(a,b)$ acts by $x\mapsto ax\bar b$
on the four real coordinates of a quaternion. Simultaneous negation
preserves the action. The 16 basis-pair matrices form the columns of the
linear decoder $T$ with $T^\mathsf{T}T=4I_{16}$ in the tested basis.
Its inverse on $SO(4)$ returns the rank-one matrix $ab^\mathsf{T}$.
Contracting the decoder against $E^\mathsf{T}$ gives a $4\times4$
score matrix. The leading singular-vector pair maximizes the bilinear
score. This agrees with the full matrix Procrustes optimum in the tested
cases. Hanson also treats 4D alignment in Chapter 20 of the book.

**Octonion sandwiches.** For unit $q=a+u$ with imaginary $u$,
alternativity and the octonion cross product give
$$
C_q=(2a^2-1)I_7+2uu^\mathsf{T}+2a[u]_\times.
$$
The trace is $12a^2-5$. The symmetric part then determines
$uu^\mathsf{T}$, and the skew part determines $au$ by contraction
with the seven basis cross-product matrices. Their Frobenius Gram
matrix is $6I_7$, since for unit $u$ the cross product is an
isometry on the six-dimensional orthogonal complement of $u$.
These blocks reconstruct $qq^\mathsf{T}$, including on the
scalar-zero equator. The image is a seven-dimensional family in
$SO(7)$. The tested out-of-family rotation is
`diag(-1,-1,1,1,1,1,1)`. For cloud columns $[I_7,-I_7]$, unrestricted
SVD gives zero SSE and the restricted eigensolver gives SSE 16.
Composition of the matrices is distinct from octonion multiplication
of their parameters. In CayleyKernel’s basis,
$C_{e_1 e_2}(e_4)=-e_4$ while $C_{e_1}C_{e_2}(e_4)=e_4$.

**Norm composition and singular sandwiches.** Write
$L_a=\sum_i a_iL_{e_i}$. The integer diagonal and mixed coefficients
of $L_a^\mathsf{T}L_a-\|a\|^2I$ all vanish for dimensions 1, 2, 4, and
8. This finite check covers every real coefficient vector because the
expression is quadratic. In dimension 16, all diagonal coefficients
still vanish and 42 of 120 mixed coefficients fail. The exact witness
$(e_3+e_{10})(e_6-e_{15})=0$ persists under the embedding in dimension
32. Normalizing the first factor gives a unit element whose conjugate
is a two-sided reciprocal and whose left multiplication and sandwich
operators still have nonzero kernels. This separates the algebraic
failure of a proposed rotation decoder from the topological obstruction
to continuously choosing a lift.

## References

- Andrew J. Hanson (2024), *Visualizing More Quaternions*, Chapters 13
  and 20 and Appendices I and N. [Publisher](https://doi.org/10.1016/C2021-0-01777-6)
- Yi Zhou et al. (2019), “On the Continuity of Rotation Representations in
  Neural Networks.” [CVPR paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.html)
- Chen Lin, Andrew J. Hanson, and Sonya M. Hanson (2023), “Algebraically
  Rigorous Quaternion Framework for the Neural Network Pose Estimation
  Problem.” [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Lin_Algebraically_Rigorous_Quaternion_Framework_for_the_Neural_Network_Pose_Estimation_ICCV_2023_paper.pdf)
- Andrew J. Hanson and Sonya M. Hanson (2022), “Exploring the Adjugate
  Matrix Approach to Quaternion Pose Extraction.” [arXiv:2205.09116](https://arxiv.org/abs/2205.09116)
- Andrew J. Hanson (2020), “The Quaternion-Based Spatial Coordinate and
  Orientation Frame Alignment Problems.” The supplement covers 4D alignment.
  [arXiv:1804.03528](https://arxiv.org/abs/1804.03528)
