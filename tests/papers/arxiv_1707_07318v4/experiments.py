"""Paper laws, literal formula audits, and kernel-backed dense experiments.

The existing generic 32-law evaluator is a paper model, not a kernel oracle.
All high-dimensional products here terminate in trusted kernel quaternion products.
"""

from itertools import product

import CayleyKernel as ck
import numpy as np

from tests.support.shuffle import tree2
from tests.papers.arxiv_1707_07318v4.test_desktop_historical_1707_07318v4 import PAIRS, TRIPLES, sign

KINDS = ("P0", "P1", "P2", "P3", "P0T", "P1T", "P2T", "P3T")


def omega(p, q, kind):
    return sign(int(p), int(q), *PAIRS[kind])


def conjugate(x):
    out = x.copy()
    out[..., 1:] *= -1
    return out


class Products:
    def __init__(self, mode, precision):
        self.mode = mode
        self.calls = 0
        self.xp = np
        if mode == "gpu":
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() < 1 or not ck.loaded():
                raise RuntimeError("GPU requires a CUDA device and compiled CayleyKernel")
            self.xp = cp
        self.dtype = getattr(self.xp, precision)

    def array(self, x):
        return self.xp.asarray(x, dtype=self.dtype)

    def host(self, x):
        return self.xp.asnumpy(x) if self.mode == "gpu" else np.asarray(x)

    def mul(self, x, y, kind):
        """Explicit recursive laws, shuffle coordinates; kernel leaves have dim <= 4."""
        size = x.shape[-1]
        if size <= 4:
            # Bit reversal converts shuffle indexing to the kernel's block indexing.
            order = (
                [int(f"{i:0{size.bit_length() - 1}b}"[::-1], 2) for i in range(size)]
                if size > 1
                else [0]
            )
            a, b = x[..., order], y[..., order]
            if kind < 4:
                a, b = b, a  # all four untransposed laws have the opposite quaternion table
            self.calls += 1
            if self.mode == "gpu":
                z = ck.multiply(a, b)
            else:
                shape = a.shape
                z = np.stack(
                    [
                        ck.cpu_multiply(u, v)
                        for u, v in zip(a.reshape(-1, size), b.reshape(-1, size), strict=True)
                    ]
                ).reshape(shape)
            return z[..., order]
        a, b, c, d = x[..., ::2], x[..., 1::2], y[..., ::2], y[..., 1::2]
        m = lambda u, v: self.mul(u, v, kind)
        k = kind % 4
        first = m(c, a) if k < 2 else m(a, c)
        if kind < 4:
            first -= m(conjugate(b), d) if k % 2 == 0 else m(d, conjugate(b))
            second = (
                (m(d, conjugate(a)) + m(b, c)) if k % 2 == 0 else (m(conjugate(a), d) + m(c, b))
            )
        else:
            first -= m(b, conjugate(d)) if k % 2 == 0 else m(conjugate(d), b)
            second = (
                (m(a, d) + m(conjugate(c), b)) if k % 2 == 0 else (m(d, a) + m(b, conjugate(c)))
            )
        out = self.xp.empty_like(x)
        out[..., ::2], out[..., 1::2] = first, second
        return out


def exact_product(x, y, kind):
    out = np.zeros(len(x), dtype=np.result_type(x, y))
    for p in np.flatnonzero(x):
        for q in np.flatnonzero(y):
            out[p ^ q] += x[p] * y[q] * omega(p, q, kind)
    return out


def exact_cases(cutoff, max_bit):
    """Finite enumeration; literal assertions are kept separate from proposed repairs."""
    records = []

    def add(case, checks, claim, role="paper-claim"):
        checks = list(checks)
        bad = [w for ok, w in checks if not ok]
        records.append(
            dict(
                case=case,
                claim=claim,
                role=role,
                count=len(checks),
                violations=len(bad),
                witnesses=bad[:8],
                tolerance=0,
                status=("contradicted" if bad else "agreement")
                if role == "paper-claim"
                else ("fail" if bad else "pass"),
            )
        )

    initial, full = [], []
    for f, g in product(range(8), range(4)):
        cyclic = lambda p, q: sign(p, q, f, g) == sign(q, p ^ q, f, g) == sign(p ^ q, p, f, g)
        if all(
            cyclic(p, q)
            for s in range(1, cutoff // 2)
            for p, q in [(2 * s, 1), (1, 2 * s), (2 * s, 2 * s + 1)]
        ):
            initial.append([f, g])
        if all(cyclic(p, q) for p in range(1, cutoff) for q in range(1, cutoff) if p != q):
            full.append([f, g])
    add(
        "candidate-elimination",
        [
            (
                len(initial) == 16 and full == [list(x) for x in sorted(PAIRS)],
                dict(initial=initial, full=full),
            )
        ],
        "Sections 7-8, Tables 7.1 and 8.1",
    )
    for kind, name in enumerate(KINDS):
        add(
            f"transpose-{name}",
            (
                (omega(p, q, kind) == omega(q, p, (kind + 4) % 8), [p, q])
                for p, q in product(range(cutoff), repeat=2)
            ),
            "Sections 9,14",
        )

        # Literal Section 13 cells, with each recursive call using the independently defined law.
        def cells(r, s):
            w = lambda a, b: omega(a, b, kind)
            k = kind % 4
            ee = w(s, r) if k < 2 else w(r, s)
            if kind < 4:
                return [
                    ee,
                    (-1 if r else 1) * (w(s, r) if k % 2 == 0 else w(r, s)),
                    w(r, s) if k % 2 == 0 else w(s, r),
                    (1 if r else -1) * (w(r, s) if k % 2 == 0 else w(s, r)),
                ]
            return [
                ee,
                w(r, s) if k % 2 == 0 else w(s, r),
                (-1 if s else 1) * (w(s, r) if k % 2 == 0 else w(r, s)),
                (1 if s else -1) * (w(r, s) if k % 2 == 0 else w(s, r)),
            ]

        add(
            f"section13-{name}",
            (
                (omega(2 * r + u, 2 * s + v, kind) == cells(r, s)[2 * u + v], [r, s, u, v])
                for r, s in product(range(cutoff // 2), repeat=2)
                for u, v in product(range(2), repeat=2)
            ),
            "Section 13, pp.16-17",
        )
        triples = TRIPLES[kind % 4]
        if kind >= 4:
            triples = [(p, r, q) for p, q, r in triples]
        add(
            f"fano-{name}",
            ((omega(p, q, kind) == 1 and (p ^ q) == r, [p, q, r]) for p, q, r in triples),
            "Section 10 printed seven triples, pp.10-11",
        )

        def successors(p, q):
            r = p ^ q
            if kind % 4 < 2:
                first = (2 * r, 2 * q, 2 * p)
            else:
                first = (2 * p, 2 * q, 2 * r)
            if kind % 2 == 0:
                return [
                    first,
                    (2 * p, 2 * q + 1, 2 * r + 1),
                    (2 * p + 1, 2 * q, 2 * r + 1),
                    (2 * p + 1, 2 * q + 1, 2 * r),
                ]
            return [
                first,
                (2 * r + 1, 2 * q + 1, 2 * p),
                (2 * r + 1, 2 * q, 2 * p + 1),
                (2 * r, 2 * q + 1, 2 * p + 1),
            ]

        add(
            f"successors-{name}",
            (
                (omega(a, b, kind) == 1 and (a ^ b) == c, [p, q, a, b, c])
                for p, q in product(range(1, cutoff // 2), repeat=2)
                if p != q and omega(p, q, kind) == 1
                for a, b, c in successors(p, q)
            ),
            "Equations (9.4)-(9.7), p.10",
        )
        blocks = [
            [1, 1, 1, -1],
            [1, -1, 1, 1],
            [1, 1, 1, -1],
            [1, -1, 1, 1],
            [[-1, 1, 1, 1], [-1, -1, -1, -1], [1, 1, 1, 1], [1, -1, -1, -1]][kind % 4],
        ]
        if kind >= 4:
            blocks = [[b[0], b[2], b[1], b[3]] for b in blocks]
            blocks[1], blocks[2] = blocks[2], blocks[1]

        def block_check(r, s, u, v):
            category = 0 if r == s == 0 else 1 if s == 0 else 2 if r == 0 else 3 if r == s else 4
            return (
                omega(2 * r + u, 2 * s + v, kind) == omega(r, s, kind) * blocks[category][2 * u + v]
            )

        add(
            f"table14-{name}",
            (
                (block_check(r, s, u, v), [r, s, u, v])
                for r, s in product(range(cutoff // 2), repeat=2)
                for u, v in product(range(2), repeat=2)
            ),
            "Table 14.1 p.18; D displayed positive, actual diagonal is -D",
        )
    for eq in (13, 14):

        def audit(r, s, repair=False):
            # 12.2.4 corresponds to g1 (and g3 on the transpose side).
            w = lambda a, b: omega(a, b, 3)
            actual = w(2 * r, 2 * s + 1) if eq == 13 else w(2 * r + 1, 2 * s)
            printed = w(s, s) * w(r, s) if eq == 13 else w(r, s)
            corrected = w(r, r) * w(r, s) if eq == 13 else w(s, r)
            return actual == (corrected if repair else printed), dict(
                r=r, s=s, actual=actual, printed=printed, proposed=corrected
            )

        for repair in (False, True):
            add(
                f"12.{eq}-{'repair' if repair else 'printed'}",
                (audit(r, s, repair) for r, s in product(range(cutoff // 2), repeat=2)),
                f"Equation (12.{eq}), p.15",
                "proposed-correction" if repair else "paper-claim",
            )
    add(
        "tree",
        ((tree2(p, q) == omega(p, q, 2), [p, q]) for p, q in product(range(cutoff), repeat=2)),
        "Table 16.1 p.21",
    )
    add(
        "tree-example",
        [(omega(93, 37, 2) == -1 and 93 ^ 37 == 120, [93, 37, 120])],
        "Section 16 worked example",
    )
    add(
        "ratio-16.1",
        (
            (omega(p, q, 2) == (1 if q > p else -1), dict(p=p, q=q, sign=omega(p, q, 2)))
            for p in range(1, cutoff)
            for q in range(1, cutoff)
            if (p < q and 2 * q < 3 * p) or (3 * q > 2 * p and q <= p)
        ),
        "Equation (16.1), including printed q/p=1 endpoint",
    )
    add(
        "ratio-open-interior",
        (
            (omega(p, q, 2) == (1 if q > p else -1), dict(p=p, q=q))
            for p in range(1, cutoff)
            for q in range(1, cutoff)
            if (p < q and 2 * q < 3 * p) or (3 * q > 2 * p and q < p)
        ),
        "Proposed endpoint exclusion for (16.1)",
        "extension",
    )
    for eq in (2, 3, 4):

        def family():
            for m in range(1, max_bit + 1):
                for n in range(m):
                    for r, s in product(range(1 << n), repeat=2):
                        p, q = {
                            2: (2**n + r, 2**m + s),
                            3: (2**m + 2**n + r, 2**n + s),
                            4: (2**m + r, 2**m + 2**n + s),
                        }[eq]
                        yield omega(p, q, 2) == 1, dict(m=m, n=n, r=r, s=s, p=p, q=q)

        add(f"16.{eq}", family(), f"Equation (16.{eq}) p.21; 0<=r,s<2^n and n<m<=max_bit")
    return records


def dense_cases(engine, levels, samples, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for level in levels:
        dim = 1 << level
        # Integer controls remain exactly representable for these bounded default sizes.
        x = rng.integers(-2, 3, size=(samples, dim))
        y = rng.integers(-2, 3, size=(samples, dim))
        z = rng.integers(-2, 3, size=(samples, dim))
        for kind, name in enumerate(KINDS):
            m = lambda a, b: engine.mul(a, b, kind)
            a, b, c = map(engine.array, (x, y, z))
            observed = engine.host(m(a, b))
            reference = np.stack([exact_product(u, v, kind) for u, v in zip(x, y, strict=True)])
            tol = (2e-5 if engine.dtype == engine.xp.float32 else 2e-12) * dim
            residual = float(np.max(np.abs(observed - reference)))
            rows.append(
                dict(
                    case="dense-law",
                    kind=name,
                    level=level,
                    dimension=dim,
                    samples=samples,
                    residual=residual,
                    tolerance=tol,
                    role="implementation-control",
                    status="pass" if residual <= tol else "fail",
                )
            )
            fx = rng.normal(size=(samples, dim)) / np.sqrt(dim)
            fy = rng.normal(size=(samples, dim)) / np.sqrt(dim)
            # Round inputs to the requested precision before making the FP64 reference.
            fx = fx.astype(np.dtype(engine.dtype.__name__)).astype(np.float64)
            fy = fy.astype(np.dtype(engine.dtype.__name__)).astype(np.float64)
            floating = engine.host(m(engine.array(fx), engine.array(fy)))
            expected = np.stack([exact_product(u, v, kind) for u, v in zip(fx, fy, strict=True)])
            absolute = float(np.max(np.abs(floating - expected)))
            bound = (2e-5 if engine.dtype == engine.xp.float32 else 2e-12) * dim
            rows.append(
                dict(
                    case="floating-law",
                    kind=name,
                    level=level,
                    dimension=dim,
                    samples=samples,
                    residual=absolute,
                    tolerance=bound,
                    role="implementation-control",
                    input_rounding=engine.dtype.__name__,
                    reference_precision="float64",
                    status="pass" if absolute <= bound else "fail",
                )
            )
            # (xy)(zx) = x((yz)x); every nested product explicitly parenthesized.
            delta = engine.host(m(m(a, b), m(c, a)) - m(a, m(m(b, c), a)))
            norms = np.max(np.abs(delta), axis=1)
            rows.append(
                dict(
                    case="moufang",
                    kind=name,
                    level=level,
                    dimension=dim,
                    samples=samples,
                    max_residual=float(max(norms)),
                    nonzero_samples=int(np.sum(norms > tol)),
                    tolerance=tol,
                    role="paper-claim" if level == 3 else "extension",
                    octonion_control=kind in (0, 3, 4, 7) and level == 3,
                    first_witness=None
                    if not np.any(norms > tol)
                    else dict(
                        x=x[np.argmax(norms)].tolist(),
                        y=y[np.argmax(norms)].tolist(),
                        z=z[np.argmax(norms)].tolist(),
                        residual=delta[np.argmax(norms)].tolist(),
                    ),
                )
            )
            # Section 11 family, all nonzero distinct lower-half p,q.
            pairs = [(p, q) for p in range(1, dim // 2) for q in range(1, dim // 2) if p != q]
            left, right = (
                np.zeros((len(pairs), dim), dtype=int),
                np.zeros((len(pairs), dim), dtype=int),
            )
            for i, (p, q) in enumerate(pairs):
                left[i, 2 * p] = left[i, 2 * q + 1] = right[i, 2 * p + 1] = right[i, 2 * q] = 1
            result = engine.host(m(engine.array(left), engine.array(right)))
            errors = np.max(np.abs(result), axis=1)
            bad = np.flatnonzero(errors > tol)
            rows.append(
                dict(
                    case="zero-divisor-family",
                    kind=name,
                    level=level,
                    dimension=dim,
                    count=len(pairs),
                    nonzero_products=len(bad),
                    max_residual=float(max(errors)),
                    tolerance=tol,
                    role="paper-claim" if kind in (1, 2, 5, 6) else "negative-control",
                    first_witness=None
                    if not len(bad)
                    else dict(
                        p=pairs[bad[0]][0], q=pairs[bad[0]][1], product=result[bad[0]].tolist()
                    ),
                )
            )
    return rows
