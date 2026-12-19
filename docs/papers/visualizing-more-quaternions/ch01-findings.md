# Chapter 1 findings

## Hamilton products and rotations

With scalar-first coordinates and zero-based units, $i=e_1$, $j=e_2$, and
$k=e_3$. The three cyclic products are $ij=k$, $jk=i$, and $ki=j$. Reversing
the factors negates each product. Checking all basis triples establishes
associativity for the tested table by trilinearity. The three complex
subalgebras are $\operatorname{span}(1,e_a)$ for $a=1,2,3$. Each uses the
same imaginary axis for both operands.

For a unit axis $n$, the quaternion
$q=(\cos(\theta/2),n\sin(\theta/2))$ acts on imaginary $v$ by
$(qv)\bar q$. Its matrix matches Rodrigues' formula and has determinant
$+1$ in every fixture. At $\theta=\pi$ the matrix is
$2nn^\mathsf{T}-I$. At $2\pi$ the quaternion reaches the antipodal
endpoint and the rotation returns to the identity.

The Pauli representation sends $e_a$ to $-\mathrm{i}\sigma_a$. It
preserves multiplication and maps unit quaternions to $SU(2)$. The cover
argument uses the homomorphism and the axis-angle formula. Every proper
3D rotation has an axis-angle form. A quaternion in the kernel commutes
with all imaginary units, so it is real and has unit norm. The kernel
therefore consists of $\{1,-1\}$, and every fiber is an antipodal pair.

## Dual and complex coefficients

The dual pose is $r+\varepsilon d$ with $\varepsilon^2=0$ and
$d=(0,t)r/2$. Then $2d\bar r=(0,t)$ and $r\cdot d=0$. The quarter turn
about $z$ followed by translation $(1,2,3)$ sends $(1,1,1)$ to $(0,3,4)$.
The reversed order gives $(-3,2,4)$. Translation parallel to the rotation
axis produces a dual part with a nonzero scalar component. Each dual
product uses linked 4D quaternion products.

In the Pauli representation the spacetime point is
$H=tI+x\sigma_1+y\sigma_2+z\sigma_3$. Its determinant is
$t^2-x^2-y^2-z^2$. The action $H\mapsto AHA^\dagger$ with
$A=\exp(\eta\sigma_1/2)$ gives
$(t\cosh\eta+x\sinh\eta,\ x\cosh\eta+t\sinh\eta,\ y,\ z)$.
The checks cover positive, negative, and zero rapidity. The implementation
extends CayleyKernel's real CPU product by complex bilinearity, using four
real products per complex product. The fixture represents a single boost
axis and uses the matrix adjoint on the right.

## Clifford operators and the Cayley–Dickson tower

The quaternion algebra identifies with the even Clifford algebra
$\mathrm{Cl}^0(0,3)$. In 8D the associative operators $L_a(v)=e_av$
for $1\leq a\leq 7$ satisfy
$L_aL_b+L_bL_a=-2\delta_{ab}I$. These operator relations coexist with
$(e_1e_2)e_5=-e_6$ and $e_1(e_2e_5)=e_6$ in octonion multiplication.
The operator identities give left alternativity by expanding $L_x^2$ for
$x=x_0+\sum_a x_a e_a$. Conjugation gives the right identity.

For dimensions 1, 2, 4, and 8, the suite checks every coefficient of
$L(x)^\mathsf{T}L(x)=\lVert x\rVert^2 I$ on the real algebra. The
diagonal coefficients are $L_a^\mathsf{T}L_a$ and the mixed ones are
$L_a^\mathsf{T}L_b+L_b^\mathsf{T}L_a$. This certifies norm composition
for the tested tables and rules out nonzero zero divisors in those
dimensions.

For dimensions 16, 32, and 64, $a=e_3+e_{10}$ and $b=e_6-e_{15}$
satisfy $ab=ba=0$ with both inputs nonzero. The left-alternativity
defect $(aa)b-a(ab)$ equals $-2b$. Changing the sign in $b$ yields
$a(e_6+e_{15})=2(e_5+e_{12})$, a norm ratio of $\sqrt 2$. Conjugation
reversal, flexibility $(xy)x=x(yx)$, and the fourth-power identity
$((xx)(xx))=x(x(xx))$ pass on the tested dense integer fixture at
each dimension from 4D through 64D.

For the same $a$, the integer Gram matrix $G=L_a^\mathsf{T}L_a$
satisfies $G(G-2I)(G-4I)=0$, $\operatorname{tr}G=2d$, and
$\operatorname{tr}(G^2)=6d$ in each tested dimension $d$. Symmetry and
the polynomial restrict its eigenvalues to $0,2,4$. The traces give
their multiplicities and therefore the nullity of $L_a$.

| $d$ | Nullity | Multiplicity of $2$ | Multiplicity of $4$ |
| ---: | ---: | ---: | ---: |
| 16 | 4 | 8 | 4 |
| 32 | 8 | 16 | 8 |
| 64 | 16 | 32 | 16 |

An additional sparse certificate replaces the sedenion upper-half bit
with $h=2^{79}$. The product
$(e_3+e_{h+2})(e_6-e_{h+7})$ cancels in the two output coordinates
$5$ and $h+4$. All four product signs agree with the independent
recursive doubling rule. The certificate uses four basis products in
the dimension-$2^{80}$ algebra with constant-size sparse storage.

These are exact certificates for the recorded algebra sizes and
fixtures. The CPU product returns float64, and the bounded integer
fixtures keep every intermediate integer exactly representable. The
Gram polynomial and traces use int64 after the kernel columns agree
with the integer doubling oracle. The rotation and spacetime checks use
an absolute tolerance of $10^{-12}$.
