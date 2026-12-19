# Experiment guide

Read [the summary](math-0702075v2.md) for the reviewed PDF identity.
Run commands and required return files are in [REPRODUCE](REPRODUCE.md).
All cases run on CPU without a GPU. Explicit GPU mode requires CuPy, a
device and the compiled CayleyKernel library; failure produces a nonzero
exit status and a saved report. There is no CPU product fallback.

## Cases and falsifiable questions

| Case | Paper location | Design, controls, and interpretation |
| --- | --- | --- |
| `formula` | Proposition 4.1, Theorem 4.5, Remark 4.6, pp.8-10 | Dense seeded integer quadruples in C-perp, a dependent control, and an explicitly C-orthogonal control. Compare the full three-term formula and orthogonality of its components. Test the simpler formula only where its hypotheses hold. Finite samples support an identity but do not prove it for all inputs. |
| `d_locus` | Definition 6.1, Theorems 5.10, 6.7, 6.12, pp.13-16 | Independently compute all three D conditions from the Hermitian product and exact source kernels, then compare target nullity to the predicted sum or sum+4. Include dependent, complex-dependent, orthogonal, recursively maximal D, and annihilator-obstruction fixtures. Save source/target spectra and rational bases; check the off-locus H-perp conclusion. |
| `off_locus` | Proposition 5.2, equations (5.3)-(5.6), Q6.8, pp.12-15 | On the explicit off-D pair a=b from the recursive construction, parametrize z=alpha*a+x and w=beta*b+y, then solve z*a+b*w=0 and pc(a*w-z*b)=0. Compare the rank and exact product residual of the mapped basis with the whole measured target kernel. A finite constructive description, not a general geometric classification. |
| `sensitivity` | D-locus dimension jump, Theorems 6.7/6.12 | Extension: a=e1, b=e2+t*e1, t=0 and powers of two. Algebraically the nullity is 4 at zero and 0 for nonzero t in this family. Save all singular values and rank thresholds; a numerical nullity discrepancy near the threshold is reported as lost resolution, not a contradiction. Test operator action on a seeded probe. |
| `families` | Lemma 4.12, Corollary 4.13, Q4.14, pp.11-12 | Build the recursive family of size 2^(n-3), verify its independent zero products, then solve the entire common right-annihilator constrained to imaginary vectors orthogonal to the family. A nonzero direction gives a candidate larger family and is checked in both product orders. A zero-dimensional extension space proves only that this fixed family cannot be extended by one direction. |
| `large` | Prop.5.11, Prop.8.2, Lemmas 8.8/8.9, pp.13,19-21 | One-slot maximal lifts, both-slot sharpness witnesses, and (i_n,e1) outside H-perp. Compare exact nullities with 2^(n+1)-4*(n+1)+4, 2^(n+1)-8*n+12, and 2^n-4 respectively. Lemma 8.9 is stated for n>=4; n=3 is its construction's base control. Does not settle Q8.3 or global stability. |
| `discrepancies` | Lemma 2.15, Cor.2.18, Lemma 6.9, pp.6-7,15 | Preserve the literal printed assertions, record explicit counterexamples, and check the restricted projection control and the Ann(a) division condition separately. A pass reproduces disagreement with the printed generality/uniqueness, not agreement. |

Default source levels are 3,4,5,6 (dimensions 8,16,32,64); doubled target
dimensions reach 128. Level 7 is opt-in and reaches dimension 256. The
discrepancy division witness at source level n lives in A_(n+1).

## Coordinates and parenthesization

Coefficient e0 is real; i_n=e_(2^(n-1)). Define
B(a,b)=(a+b, i_n*(-a+b))=sqrt(2)*{a,b}. Structural inputs and B-lifts use
integer coefficients. Multiplying a nonzero element by a scalar does not
change its annihilator, so unit normalization is unnecessary for dimension
tests. It remains essential for geometric claims about unit loci.

Theorem 4.5 is tested in exactly this scaled form:

```text
B(a,b)*B(x,y) = 2*( B(perp(a*x),perp(b*y))
                     + tilde(pc(x*a+b*y))
                     + (tilde(pc(a*y-x*b)))*J ).
```

The parentheses in the last term select a single product after projection.
The suite never substitutes a reassociated expression. The off-locus
constraint equations retain z*a, b*w, a*w and z*b in their printed orders.

## Arithmetic, controls and limits

CPU algebra products use CK.cpu_multiply in float64. GPU algebra products
use compiled CK.multiply in the requested float64 or float32. Input
generation, coordinate operations, conjugation signs, projections,
transposition, reductions and all NumPy/SymPy linear algebra are on the
host. GPU results measure GPU products with host analysis; they are not
GPU SVD benchmarks. Host coordinate operations use float64, with operands
cast to product precision at every CK call.

Structural matrices with exactly integral measured entries bounded in
magnitude by 2^24 are eligible for rational nullspace calculations. There
is no rounding of floating matrices to manufacture certificates. Rational
bases are serialized as strings. The exact rank is the number of columns
minus the nullspace dimension computed over Q. These certificates concern
the measured operators assembled using trusted CK products. They do not
test the correctness of the kernel's basis table.

Numerical rank uses tau=32*eps*d*max(1,s_max) and saves nullities for
0.1*tau, tau and 10*tau. Here eps is the product precision, d the operator
dimension and s_max the largest singular value; SVD itself uses host
float64. Each equality residual has its own saved tolerance with the same
size/scale rule. Structural exact ranks must also agree with numerical
ranks. Sensitivity rows save the final B coordinates at product precision
and whether they have collapsed to the zero-perturbation fixture. Even
when t itself is representable, the coefficients 1+t and -1+t can round
to their unperturbed values. Construction/product-input rounding and SVD
resolution are separate limitations. Sensitivity rows deliberately do
not assert that tiny positive singular values are resolved.

No spatial or series truncation is used. The finite level cutoff restricts
the algebras investigated and the finite random sample count restricts
coverage. The dyadic t-grid is a finite probe, not a limit calculation.
Changing precision, level or seed can reveal more behavior but cannot
prove arbitrary-n identities, classify every real family, establish
diffeomorphisms, or answer all three open questions.

## Report contract

Each run exclusively creates a child directory of `validation-output/`
and refuses an existing directory. It checkpoints `report.json` after
each row and records requested/completed jobs, failures, parameters,
seeds, precision, levels, complete input vectors and their hashes,
spectra, exact bases where applicable, residuals and tolerances, versions,
source/binary hashes and Git HEAD/dirty flags. `SHA256SUMS` covers the
current report. Setup failures also have reports; per-case exceptions
allow other cases to continue. Uncatchable process termination can leave
the last checkpoint marked running; return that checkpoint too.

Reports omit local paths, environment variables, usernames, hostnames,
Git remotes and raw exception messages/tracebacks. A GPU model and runtime
versions are reproducibility metadata. Git dirty flags signal that HEAD
alone is insufficient; per-file hashes identify the measured source.
Raw reports are not published automatically. The completed review and
scientific extracts are linked from [FINDINGS](FINDINGS.md) and
[public evidence](results/README.md); raw originals remain unchanged.
