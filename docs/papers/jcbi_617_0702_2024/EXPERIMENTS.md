# Experiment specification

Status: baseline campaign reviewed (66 records across CPU, GPU FP64 and GPU FP32);
see [Findings](FINDINGS.md) and [evidence](../jcbi-617-0702-2024/results/reviewed-v1/README.md). Code:
[runner](../../../tests/papers/jcbi_617_0702_2024/run.py).

| Report case | Paper target | Measurement and control |
| --- | --- | --- |
| `complete_enumeration`, d=4 | Quaternion counts cited on pp. 4-5; Corollaries 2,4,6 and Theorem 7 | All p^4 squares in both forms; serves as the smaller composition-dimension control |
| `complete_enumeration`, d=8 | Theorems 1,3,5; Corollaries 6 and Theorem 7; Figures 1-3 | All p^8 squares in both forms, common-coordinate square-zero intersection, printed counts and signed residuals |
| `host_quadratic_count` | Corollaries 2,4; dimension extension | Exact arbitrary-size integer convolution, d=4,8,16,32,64; printed formulas retained alongside counts |
| `unit_zero_divisor_overlap` | Theorem 7's partition premise, p. 6 | Explicit a,b,a^-1; ab and ba zero, both inverse products one, associator with explicit parentheses nonzero; d=16,32,64 |
| `seeded_sparse_extension` | Higher-dimensional extension suggested on p. 7 | Seeded two-term imaginary elements at the largest requested dimension, inverse certificates and paired annihilation count |

The baseline uses p=3,5, seed 6172024, 256 sparse samples and batches of 8192.
Seeded inputs are generated in the same order on the host for both modes; compare
records by case, prime and dimension, ignoring runtime/precision/provenance fields.
CPU mode uses exact int64 bilinear expansion with trusted CayleyKernel basis labels;
it never calls multiply or probes a CUDA device. No independent multiplication
oracle or test of kernel signs is part of this suite.

GPU mode requires both a visible CUDA device and the compiled library. Standard
products call CayleyKernel.multiply with CuPy arrays. For the last-step split form,
write x=x_lower+x_upper and y=y_lower+y_upper, with each supported half padded
to full dimension. Then split(x,y)=standard(x,y)-2 standard(x_upper,y_upper).
Both products execute on the GPU; subtraction is a CuPy operation. This changes
the last doubling parameter only and does not implement the inconsistent printed
Table 2 literally. Host work includes vector generation, conjugation/inverse
coefficients, modular reduction, equality masks, counting, convolution, comparison
and JSON serialization. Higher-dimensional convolution records are entirely host
calculations even in a GPU report.

No nontrivial powers are reassociated: square means (x x); a^-1 is a named vector,
and the certificate reports both ((a^-1 a)b) and (a^-1(ab)). Nilpotence equals
square-zero in this specified odd-characteristic quadratic model, by the argument
in the [summary](jcbi-617-0702-2024.md). Unit and ZD counts in composition dimensions
are inferred from norm counts, not exhaustive pairwise annihilator searches.
Do not extend that inference to dimension 16 and above.

The convolution starts with H(0)=1 and successively updates
H_new(r)=sum_{t in F_p} H(r-w t^2). It counts all coordinate choices exactly;
there is no discretization, asymptotic approximation or truncated series.
Enumeration has no cutoff beyond the explicitly reported p,d. The high-dimensional
sparse experiment is finite sampling, with no general absence inference from a
zero sampled-annihilation count.

CPU integer bounds are at most d(p-1)^2 per product coefficient for the supported
sizes. GPU FP32/FP64 use integer-valued inputs; the conservative split reconstruction
bound 3d(p-1)^2 is below 2^24. Reduction modulo p occurs on the host after checking
finite, exactly integral output, with tolerance zero. Float16 is intentionally
excluded because integer output exactness is not assured by this bound. The
FP32 run checks the same scientific records with another supported precision,
not continuous-valued error convergence.

`implementation_check_passed` checks measurement/control consistency or an explicit
discrepancy certificate. It never means every printed theorem agrees. In particular,
a passing intersection correction or overlap certificate reproduces a disagreement.
Signed residuals use measured minus printed counts. Additional counts remain
visible even when residuals are nonzero. `status=complete` means all configured
records and implementation checks completed, not mathematical validation of the
whole article. An unexpected check failure produces `status=failed` and a nonzero
exit, while retaining completed records. Unexpected exceptions retain their type
and a generic reason without local paths or tracebacks.
