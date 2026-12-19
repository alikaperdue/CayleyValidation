# SPDX-License-Identifier: Apache-2.0
"""Barnes-Wall lattice experiments using trusted CayleyKernel products.

Integer vectors A represent twice a lattice vector; products P represent four
times its product. All lattice decisions are exact host-side calculations.
"""

from functools import lru_cache

import CayleyKernel as ck
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form


@lru_cache(None)
def signs(d):
    return [[int(ck.twist(i, j)) for j in range(d)] for i in range(d)]


def product(a, b):
    """Exact integer bilinear extension of CK's trusted basis products."""
    d = len(a)
    s = signs(d)
    out = [0] * d
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i ^ j] += int(x) * int(y) * s[i][j]
    return out


def generators(n):
    """Return integer 2H_n, 2H'_n, via Proposition 3.10, including n=0."""
    h = p = Matrix([[1]])
    for _ in range(n):
        z = Matrix.zeros(h.rows)
        h, p = (2 * p).row_join(z).col_join(h.row_join(h)), h.row_join(z).col_join(p.row_join(p))
    return h, p


def rows(m):
    return [[int(x) for x in m.row(i)] for i in range(m.rows)]


def hnf(m):
    """Canonical column HNF of a row-generated integer lattice."""
    # A full-rank subset generates a sublattice, so its determinant is a
    # multiple of the full lattice determinant. This is a certified modulus,
    # independent of any expected paper equality, and prevents coefficient swell.
    bound = abs(int(m[: m.cols, :].det())) if m.rows >= m.cols else 0
    return hermite_normal_form(m.T, D=bound) if bound else hermite_normal_form(m.T)


def encode(m):
    return [[str(x) for x in m.row(i)] for i in range(m.rows)]


def relation(g, target):
    """Exact membership, finite index, HNF and first failed generator."""
    coordinates = g * target.inv()
    bad = next((i for i in range(g.rows) if any(x.q != 1 for x in coordinates.row(i))), None)
    a, b = hnf(g), hnf(target)
    included = bad is None
    result = {
        "included": included,
        "equal": a == b,
        "index_in_target": str(abs(a.det() / b.det())) if included else None,
        "rank": a.cols,
        "generator_count": g.rows,
        "hnf_columns_scaled": encode(a),
        "target_hnf_columns_scaled": encode(b),
        "membership_residual": "0" if included else "nonintegral coordinates",
        "tolerance": "0 (exact)",
    }
    if bad is not None:
        result["witness"] = {
            "generator_index": bad,
            "product_scaled": encode(g.row(bad))[0],
            "target_coordinates": encode(coordinates.row(bad))[0],
        }
    if a != b and a.cols == target.cols:
        reverse = target * a.T.inv()
        missing = next(
            (i for i in range(target.rows) if any(x.q != 1 for x in reverse.row(i))), None
        )
        if missing is not None:
            result["missing_target_witness"] = {
                "target_row": missing,
                "target_vector_scaled": encode(target.row(missing))[0],
                "product_hnf_coordinates": encode(reverse.row(missing))[0],
            }
    return result


class Engine:
    def __init__(self, backend, dtype):
        self.backend, self.dtype = backend, dtype
        self.replays = []
        self.calls = 0
        if backend == "gpu":
            from tests.support.gpu_support import check_compiled_kernel, device_count

            device_count()
            check_compiled_kernel()
            self.cp = ck.cp

    def products(self, a, b, label):
        """Cartesian row products; GPU replay is measured before any rounding."""
        aa, bb = rows(a), rows(b)
        exact = Matrix([product(x, y) for x in aa for y in bb])
        if self.backend == "gpu":
            x = np.repeat(np.array(aa, dtype=self.dtype), len(bb), axis=0)
            y = np.tile(np.array(bb, dtype=self.dtype), (len(aa), 1))
            actual = self.cp.asnumpy(ck.multiply(self.cp.asarray(x), self.cp.asarray(y)))
            self.calls += 1
            reference = np.array(exact.tolist(), dtype=np.float64)
            scale = max(1.0, float(np.max(np.abs(reference))))
            tolerance = 32 * float(np.finfo(self.dtype).eps) * a.cols * scale
            residual = float(np.max(np.abs(actual.astype(np.float64) - reference)))
            ok = bool(np.all(np.isfinite(actual)) and residual <= tolerance)
            self.replays.append(
                {
                    "label": label,
                    "dimension": a.cols,
                    "products": len(x),
                    "residual_scaled": residual if np.isfinite(residual) else None,
                    "tolerance_scaled": tolerance,
                    "reference_scale": scale,
                    "passed": ok,
                }
            )
            # Lattice decisions always use the exact host reference, never rounded GPU values.
        return exact


def run_level(e, n, seed, samples):
    h, p = generators(n)
    d = 2**n
    bases = {"L": h, "P": p}
    products = {a + b: e.products(x, y, a + b) for a, x in bases.items() for b, y in bases.items()}
    targets = {"LL": 2 * h, "LP": 2 * p, "PL": 2 * p, "PP": h}
    result = {
        "n": n,
        "dimension": d,
        "product_scale": 4,
        "bases_scale": 2,
        "bases": {"L": encode(h), "P": encode(p)},
        "ordinary": {},
    }
    for name, values in products.items():
        rec = relation(values, targets[name])
        if "witness" in rec:
            i = rec["witness"]["generator_index"]
            rec["witness"].update(
                {
                    "left_row": i // d,
                    "right_row": i % d,
                    "left_scaled": rows(bases[name[0]])[i // d],
                    "right_scaled": rows(bases[name[1]])[i % d],
                }
            )
        result["ordinary"][name] = rec
    # M=L + sqrt(2)P. The rational/irrational coefficient lattices are independent.
    result["balanced"] = {
        "rational": relation(products["LL"].col_join(2 * products["PP"]), 2 * h),
        "sqrt2_coefficient": relation(products["LP"].col_join(products["PL"]), 2 * p),
    }
    result["prime_closure"] = relation(products["PP"], 2 * p)
    result["reverse_into_L"] = relation(products["PL"], 2 * h)
    u = Matrix([[2 if i in (0, d // 2) else 0 for i in range(d)]])
    result["right_bridge_P_to_L"] = relation(e.products(p, u, "P*u"), 2 * h)
    # (H/2)*u/2: scale 8; target P/2 becomes 4P at this scale.
    result["right_bridge_L_to_P"] = relation(e.products(h, u, "L*u/2"), 4 * p)
    # Changing to left multiplication is an extension, not Proposition 5.11.
    result["left_bridge_P_to_L_extension"] = relation(e.products(u, p, "u*P"), 2 * h)
    rng = np.random.default_rng(seed + n)
    result["sampled_products"] = []
    for name in products:
        coefficients = rng.integers(-3, 4, size=(2, samples, d))
        x = Matrix(coefficients[0].tolist()) * bases[name[0]]
        y = Matrix(coefficients[1].tolist()) * bases[name[1]]
        # Cartesian samples are deliberate: samples^2 combinations per pair type.
        values = e.products(x, y, "sampled-" + name)
        rec = relation(products[name].col_join(values), targets[name])
        rec.pop("hnf_columns_scaled")
        rec.pop("target_hnf_columns_scaled")
        rec.update({"pair": name, "coefficients": coefficients.tolist(), "samples_each": samples})
        result["sampled_products"].append(rec)
    # Assertions are explicit paper expectations, not the exploratory outcomes.
    checks = {}
    if n >= 2:
        for name, rec in result["ordinary"].items():
            checks["5.2-" + name] = rec["included"]
        checks["5.7"] = result["ordinary"]["LL"]["equal"]
        checks["5.8"] = result["ordinary"]["LP"]["equal"]
        checks["4.5-4.6"] = all(v["equal"] for v in result["balanced"].values())
        if n == 2:
            checks["5.3"] = all(v["equal"] for v in result["ordinary"].values())
        if n in (3, 4):
            checks["5.9"] = all(
                result["ordinary"][x]["included"] and not result["ordinary"][x]["equal"]
                for x in ("PL", "PP")
            )
    if n == 1:
        checks["4.1-L-control"] = not result["ordinary"]["LL"]["included"]
        checks["4.1-M-control"] = not all(v["included"] for v in result["balanced"].values())
    if n <= 4:
        checks["5.10-prime-control"] = not result["prime_closure"]["included"]
    checks["5.11"] = all(result[k]["equal"] for k in ("right_bridge_P_to_L", "right_bridge_L_to_P"))
    if n == 3:
        checks["5.12-n3"] = result["reverse_into_L"]["equal"]
    if n == 4:
        checks["5.12-n4"] = not result["reverse_into_L"]["included"]
    for rec in result["sampled_products"]:
        if n >= 2:
            checks["sampled-" + rec["pair"]] = rec["included"]
    result["claim_checks"] = checks
    return result
