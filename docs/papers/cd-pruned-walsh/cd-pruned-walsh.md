# Pruned Walsh transforms for real Cayley–Dickson multiplication

**Reviewed text.** Seven-page manuscript, subtitle *Reusing the highest frequency bit
in every pair of coordinate directions*. No printed author, date or revision label.
The PDF metadata gives 1 December 2026 as the creation date. The exact version is
identified by the SHA-256 of `cd-pruned-walsh.pdf`.

```text
b2010720f1bb52edba07d5e8bf6e70022adfccf3fdc8f9178bd09d152b927cc6
```

## What the manuscript claims

The inputs have $N=2^n$ real coordinates in recursively concatenated order.
Page 1 uses

$$
(a,b)(c,d)=(ac-\bar d b,\;da+b\bar c).
$$

Each addition, subtraction, variable product or nontrivial constant scaling
costs one operation. Signs, permutations and copies are free. The central
claim is that some products of Walsh coefficients can be removed by reusing
the highest frequency direction. The two implemented schedules have the same
variable product count and different transform costs.

| Construction | Leading upper bound in units of $N\log_2 N$ | Where |
| --- | ---: | --- |
| Shells with ordinary butterflies | $39/4$ | pp. 1, 3–4 |
| Shells with scaled eight-point layers | $37/4$ | pp. 1, 4 |
| Shells assuming a sub-$s\log s$ Walsh circuit | $27/4+o(1)$ | pp. 1, 4 |
| Shared radix with $B=2^k$ | $33/4+21/(4k)$ for fixed $k$ | pp. 6–7 |

The first two bounds have additional linear work. For fixed radix the linear
term depends on $k$. Only the first two schedules enter the finite table.
The paper also claims logarithmic circuit depth with balanced sums for the
shell schedules. A serial loop count cannot establish parallel depth or speed.

### From products to ordered triples (p. 2)

Read cumulative parities from the low end of address $t$ into the high end of
$L(t)$ and multiply the coordinate by $q(t)=(-1)^{\lfloor |t|/2\rfloor}$,
where $|t|$ is popcount. Let $P$ be the cyclic sum of the ordered XOR form
with coefficient $\operatorname{sgn}(v-u)$ at $(u,v,u\oplus v)$.
In a two-argument call take the coefficient vector of the third argument.

For even and odd planes $(A,B)$ and $(C,D)$ after relabeling, set
$J=P(A,C)$, $K=P(B,D)$, $U=P(A+B,C+D)$. The bulk outputs are
$J-K$ and $(J+K)-U$. Repeated coarse indices require separate terms.
For every $g>0$ add

$$
(D_g B_0-B_g D_0,\; A_g D_0-C_g B_0)
$$

to the two planes at $g$, and add $B_g C_g-A_g D_g$ to odd coordinate zero.
Undo the permutation and signs, then add
$x_0 y+y_0 x-\langle x,y\rangle e_0$. This includes scalar recovery.

### Why pruning can work (pp. 3–4)

Each shell $[s,2s)$ with $s=2^p$ gets an unnormalized Walsh transform.
In an XOR triple with distinct nonzero addresses, two addresses belong to
the highest shell. Pairing frequencies in a lower direction gives two
edges with the same small-shell weight. For endpoint selectors the paper uses

$$
a\wedge b' + c\wedge d =
(a+d)\wedge(b'-c) + a\wedge c + b'\wedge d.
$$

The last two edges already occur in the highest direction. A prefix sum tree
collects their weights, and its transpose distributes output contributions.
Each surviving three-row determinant needs six variable products. Four input
transforms and two output transforms suffice across the three real channels.

### What changes with radix (pp. 5–7)

The second construction splits addresses into high blocks and $k$ low bits.
Different high addresses use a smaller ordered problem at each low-bit frequency.
Equal high addresses contribute a local ordered product against block zero.
A change of output coordinates makes local wedge factors available at intermediate
Walsh stages. The paper counts $B(k+1)/4$ wedges per block. Before sharing,
its coefficients for ordered, cyclic and real products are $4+1/k$, $6+3/k$
and $9+9/(2k)$.

With test planes $z_0,z_1$, take $z_D=z_0+z_1$ and $z_E=-z_0+z_1$.
The third test stream is their sum and carries a factor $-1/2$.
The paper counts only the intermediate values needed to form that stream,
then transposes the network. Its example $k=8$ gives 8.90625 before overhead.
Letting $k$ grow slowly enough that $B^2=o(\log N)$ yields the claimed
$33/4+o(1)$ upper bound.

## Deductions used to design the tests

- Write $m=N/2$ and $h=\log_2 m$. Summing $s/2+(p-1)s/4$ over
  $1\le p<h$ gives $m(h-1)/4$ wedges per channel. Including ties and the
  boundary gives $18m(h-1)/4+6(m-1)+(3N-2)=(9/4)Nn+(3/2)N-8$
  variable products for $n\ge2$. The scalar term simplifies to
  $x_0 y_0-\sum_{i>0}x_i y_i$.
- Each omitted triple $(1,2g,2g+1)$ has six ordered permutations.
  They give distinct basis cells after undoing the address change.
  A deliberate omission should therefore change exactly $6(m-1)$ entries
  across a complete ordered basis table.
- A scaled eight-point layer saves four operations per eight wires.
  Restoring an entire smaller input shell costs one scaling per wire.
  The break-even point is two layers. The [guide](EXPERIMENTS.md) specifies
  the tie choice in this reconstruction.
- Sharing the third stream uses $z_D+z_E=2z_1$. Multiplying by $-1/2$
  restores the coefficient of $-U$ on the odd plane. The finite reconstruction
  evaluates three channels separately and audits tap availability independently.

Whether a practical shared radix schedule improves finite counts after decoding,
and how much roundoff accumulates under severe cancellation, are separate
questions. See [findings](FINDINGS.md) for the measured counts and sign reversals.
