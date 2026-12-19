# Recovering a quaternion algebra from a Rosati pair

This experiment reproduces the trace-free symmetric plane in Lemma 2.2 of the
preprint. The input is a synthetic rational operator model of the quaternion
algebra $B=(2,3)_{\mathbb Q}$ acting by left multiplication on its four-dimensional
rational vector space. The experiment establishes algebra and trace-pairing
identities for this fixture. An abelian surface realizing the fixture was
outside the scope of the run.
[OpenAI preprint](https://github.com/openai/math/tree/main/preprints/Quaternionic-Division-Points-on-Curves-in-the-Siegel-Threefold-September-24-2026)

## Fixture and arithmetic

Write $i^2=2$, $j^2=3$, $ij=-ji=k$, and use the Rosati involution
$x^\dagger=k^{-1}\bar{x}k$. CayleyKernel supplies the signed basis products.
For each term, overlap in the $i$ and $j$ generator bits contributes factors
of $-2$ and $-3$, respectively, to replace the standard basis squares.
The script uses exact integer and rational coefficients. Its independent
oracle multiplies $4\times4$ left-regular matrices constructed directly from
the symbol relations. For those matrices $M(x)$, it computes the pairing as
$\frac14\operatorname{Tr}(M(x)M(y))$, the normalization in Lemma 2.2.

## Findings

| Check | Observed result |
| --- | --- |
| Rosati fixed space | Basis $1,i,j$. The trace-free fixed plane has basis $i,j$. |
| Faithful action | Evaluating the four basis matrices at $1$ gives the four original basis vectors, so their matrix span has rank four. |
| Symplectic adjoint | The form $\psi(x,y)=\operatorname{Trd}(\bar{x}ky)$ has the independent pairings $\psi(1,k)=\psi(i,j)=-12$ and is alternating and nondegenerate. The adjoint identity held on seven elements. |
| Matrix oracle | All 49 ordered product comparisons agreed exactly, covering the four basis elements, the labeled pair, and one mixed rational vector. |
| Ordered products | For $u=i+j$ and $v=2i-j$, the products were $uv=1-3k$ and $vu=1+3k$. |
| Gram matrix | $\begin{pmatrix}5&1\\1&11\end{pmatrix}$, with determinant $54$. Both leading principal minors are positive. |
| Recovered symbol | With $w=v-u/5$, the test gave $u^2=5$, $w^2=54/5$, and $uw=-wu=-3k$. Thus $u,w$ generate $B$ with symbol $(5,54/5)_{\mathbb Q}$. |

The reduced norm is $x_0^2-2x_1^2-3x_2^2+6x_3^2$. The script checked its
diagonal coefficients and all mixed terms. The equation $s^2-2t^2=0$ over
$\mathbb F_3$ has only $(0,0)$ as a solution. A primitive $3$-adic norm-zero
vector would therefore have $3$ dividing its first two coordinates. After
dividing the norm equation by $3$, the same test gives divisibility of its
last two coordinates, contradicting primitivity. The norm is anisotropic
over $\mathbb Q_3$, certifying that $B$ is division there and over $\mathbb Q$.

At the real place the script represents $i/\sqrt{2}$ by
$\operatorname{diag}(1,-1)$ and $j$ by $\begin{pmatrix}0&3\\1&0\end{pmatrix}$.
They anticommute, have the required squares, and together with their
product and the identity span $M_2(\mathbb R)$. This certifies real splitting.

## Reproduce

From the CayleyValidation root, with CayleyKernel installed or on the Python
import path, run:

```bash
CAYLEY_KERNEL_CPU_BACKEND=python \
  python3 -m unittest -v tests.papers.internal_quaternionic_division_points.test_01_recover_quaternion
```

For the local source checkout without installation, prepend
`PYTHONPATH=/home/alika/project/CayleyKernel/CayleyKernel`
to the command. The focused test passed with Python 3.12.3 and 3.14.3 on
CayleyKernel revision `1344e4a95ea718171da8edf49e83e87011613adf`.
Both executions used the exact Python CPU basis backend. This run covered
one symbol, one rational operator fixture, and the stated local arithmetic.
