"""Exact finite-field claim investigation. GPU mode never falls back to CPU."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from functools import lru_cache
from pathlib import Path

# Basis signs are trusted inputs, using a reproducible host implementation.
os.environ["CAYLEY_KERNEL_CPU_BACKEND"] = "python"
import CayleyKernel as ck
import numpy as np

PAPER = "jcbi-617-0702-2024"
PDF_SHA256 = "5e83a7ad9e0f0a673c04bfe57bcc1747209561df1bd47b9fd204b5e65ddb2bed"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def table(d):
    return [[int(ck.basis(i + 1, j + 1)) for j in range(d)] for i in range(d)]


def cpu_product(a, b, p, split=False):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    d = a.shape[-1]
    out = np.zeros_like(a)
    for i, row in enumerate(table(d)):
        for j, label in enumerate(row):
            sign = (1 if label > 0 else -1) * (-1 if split and i >= d // 2 and j >= d // 2 else 1)
            out[..., abs(label) - 1] += sign * a[..., i] * b[..., j]
    return out % p


class Products:
    def __init__(self, mode, precision):
        self.mode, self.precision = mode, precision
        self.max_rounding_residual = 0.0
        self.calls = 0
        if mode == "gpu":
            # No shared skip helper: prerequisites are mandatory here.
            if ck.cp is None or not ck.loaded():
                raise RuntimeError("gpu_prerequisite_missing")
            if ck.cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("gpu_device_missing")

    def __call__(self, a, b, p, split=False):
        self.calls += 1
        if self.mode == "cpu":
            return cpu_product(a, b, p, split)
        cp = ck.cp
        a = cp.asarray(a, dtype=self.precision)
        b = cp.asarray(b, dtype=self.precision)
        out = ck.multiply(a, b)
        if split:
            # Change only the last doubling parameter. Standard product minus
            # twice the product of the two upper-half-supported operands.
            ah, bh = a.copy(), b.copy()
            ah[..., : a.shape[-1] // 2] = 0
            bh[..., : b.shape[-1] // 2] = 0
            out = out - 2 * ck.multiply(ah, bh)
        raw = cp.asnumpy(out)
        if not np.isfinite(raw).all():
            raise ArithmeticError("nonfinite_device_output")
        residual = float(np.max(np.abs(raw - np.rint(raw))))
        self.max_rounding_residual = max(self.max_rounding_residual, residual)
        if residual != 0:
            raise ArithmeticError("nonintegral_device_output")
        return np.rint(raw).astype(np.int64) % p


def vectors(p, d, batch):
    for start in range(0, p**d, batch):
        ids = np.arange(start, min(start + batch, p**d), dtype=np.int64)
        yield np.stack([(ids // p**j) % p for j in range(d)], axis=-1)


def histogram(p, weights):
    counts = [1] + [0] * (p - 1)
    for w in weights:
        nxt = [0] * p
        for r, count in enumerate(counts):
            for x in range(p):
                nxt[(r + w * x * x) % p] += count
        counts = nxt
    return counts


def formula_counts(p, d, split):
    weights = [1] * d
    if split:
        weights[d // 2 :] = [-1] * (d // 2)
    imag = histogram(p, weights[1:])
    total = histogram(p, weights)
    return {
        "idempotents": imag[-(pow(2, -1, p) ** 2) % p] + 2,
        "nilpotents_including_zero": imag[0],
        "norm_zero_including_zero": total[0],
    }


def printed(p, d):
    zd = p ** (d - 1) + p ** (d // 2) + p ** (d // 2 - 1)
    return {
        "idempotents": p ** (d - 2) + p ** (d // 2 - 1) + 2,
        "nilpotents_including_zero": p ** (d - 2),
        "zero_divisors": zd,
        "units": p**d - zd,
    }


def enumerate_case(prod, p, d, batch):
    counts = [
        {"idempotents": 0, "nilpotents_including_zero": 0, "norm_zero_including_zero": 0}
        for _ in range(2)
    ]
    intersection = 0
    for x in vectors(p, d, batch):
        nil_masks = []
        for split in (False, True):
            square = prod(x, x, p, split)
            nil = np.all(square == 0, axis=-1)
            nil_masks.append(nil)
            weights = np.ones(d, dtype=np.int64)
            if split:
                weights[d // 2 :] = -1
            n = np.sum(x * x * weights, axis=-1) % p
            c = counts[int(split)]
            c["idempotents"] += int(np.count_nonzero(np.all(square == x, axis=-1)))
            c["nilpotents_including_zero"] += int(np.count_nonzero(nil))
            c["norm_zero_including_zero"] += int(np.count_nonzero(n == 0))
        intersection += int(np.count_nonzero(nil_masks[0] & nil_masks[1]))
    return counts, intersection


def overlap(prod, p, d):
    a = np.zeros(d, dtype=np.int64)
    a[1] = a[10] = 1
    b = np.zeros(d, dtype=np.int64)
    b[4] = 1
    b[15] = p - 1
    inv = (-a * pow(2, -1, p)) % p
    one = np.zeros(d, dtype=np.int64)
    one[0] = 1
    ab, ba = prod(a, b, p), prod(b, a, p)
    ai, ia = prod(a, inv, p), prod(inv, a, p)
    left = prod(ia, b, p)
    right = prod(inv, ab, p)
    valid = (
        not np.any(ab) and not np.any(ba) and np.array_equal(ai, one) and np.array_equal(ia, one)
    )
    return {
        "a": a.tolist(),
        "b": b.tolist(),
        "inverse": inv.tolist(),
        "ab": ab.tolist(),
        "ba": ba.tolist(),
        "a_inverse": ai.tolist(),
        "inverse_a": ia.tolist(),
        "left_(inverse_a)_b": left.tolist(),
        "right_inverse_(ab)": right.tolist(),
        "certificate_valid": bool(valid),
        "associator_nonzero": bool(np.any(left != right)),
    }


def revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance():
    root = Path(__file__).resolve().parents[3]
    kernel = Path(ck.__file__).resolve().parent
    files = {"validation/" + f.name: sha(f) for f in Path(__file__).parent.glob("*.py")}
    files.update({"kernel/" + f.name: sha(f) for f in kernel.glob("*.py")})
    # Hash loaded native GPU library when available; never export its local path.
    lib = getattr(ck, "_lib", None)
    native = Path(lib._name) if lib is not None and getattr(lib, "_name", None) else None
    return {
        "validation_revision": revision(root),
        "kernel_revision": revision(kernel.parent),
        "source_sha256": files,
        "compiled_library_sha256": sha(native) if native and native.is_file() else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "host_basis_backend": "python",
    }


def investigate(args, report):
    prod = Products(args.mode, args.precision)
    report["runtime"] = {
        "cupy": ck.cp.__version__ if args.mode == "gpu" else None,
        "kernel_abi": ck.abi_version() if args.mode == "gpu" else None,
    }
    if args.mode == "gpu":
        report["runtime"].update(
            {
                "cuda_runtime": ck.cp.cuda.runtime.runtimeGetVersion(),
                "cuda_driver": ck.cp.cuda.runtime.driverGetVersion(),
                "compute_capability": ck.cp.cuda.Device().compute_capability,
            }
        )

    def record(case, p, d, measurements, ok):
        report["records"].append(
            {
                "case": case,
                "p": p,
                "dimension": d,
                "measurements": measurements,
                "implementation_check_passed": bool(ok),
            }
        )
        if not ok:
            report["failures"].append({"case": case, "p": p, "dimension": d})
        # Persist completed scientific measurements even if a later case fails.
        save(args.output, report)

    for p in args.primes:
        for d in (4, 8):
            counts, intersection = enumerate_case(prod, p, d, args.batch)
            expected = [formula_counts(p, d, s) for s in (False, True)]
            measures = {
                "enumerated": counts,
                "quadratic_control": expected,
                "printed": printed(p, d),
                "enumeration_size": p**d,
                "printed_residuals": [
                    {
                        k: c[k] - printed(p, d)[k]
                        for k in ("idempotents", "nilpotents_including_zero")
                    }
                    for c in counts
                ],
            }
            if d == 8:
                measures.update(
                    {
                        "coordinate_intersection": intersection,
                        "printed_intersection": p**3 + p * p - p,
                        "intersection_residual": intersection - (p**3 + p * p - p),
                        "factorized_intersection_control": p * p * (p**3 + p * p - p),
                    }
                )
            for c in measures["enumerated"]:
                # Only composition dimensions: definitions exclude zero from ZD.
                c["nonzero_zero_divisors"] = c["norm_zero_including_zero"] - 1
                c["units"] = p**d - c["norm_zero_including_zero"]
            measures["classification_printed_residuals"] = [
                {
                    "nonzero_zero_divisors": c["nonzero_zero_divisors"]
                    - printed(p, d)["zero_divisors"],
                    "norm_zero_including_zero": c["norm_zero_including_zero"]
                    - printed(p, d)["zero_divisors"],
                    "units": c["units"] - printed(p, d)["units"],
                }
                for c in counts
            ]
            ok = all(all(c[k] == e[k] for k in e) for c, e in zip(counts, expected))
            ok = ok and (d != 8 or intersection == p * p * (p**3 + p * p - p))
            record("complete_enumeration", p, d, measures, ok)
        for d in args.dimensions:
            c = [formula_counts(p, d, s) for s in (False, True)]
            record(
                "host_quadratic_count",
                p,
                d,
                {"computed": c, "printed": printed(p, d), "total_elements": p**d},
                all(
                    v["idempotents"] == printed(p, d)["idempotents"]
                    and v["nilpotents_including_zero"] == printed(p, d)["nilpotents_including_zero"]
                    for v in c
                ),
            )
            if d >= 16:
                certificate = overlap(prod, p, d)
                record(
                    "unit_zero_divisor_overlap",
                    p,
                    d,
                    certificate,
                    certificate["certificate_valid"] and certificate["associator_nonzero"],
                )
        # Seeded sparse two-term elements explore the scope beyond one witness.
        rng = np.random.default_rng(args.seed + p)
        d = max(args.dimensions)
        x = np.zeros((args.samples, d), dtype=np.int64)
        for row in x:
            i, j = rng.choice(np.arange(1, d), size=2, replace=False)
            row[i], row[j] = 1, p - 1
        inverse = -x * pow(2, -1, p) % p
        one = np.zeros_like(x)
        one[:, 0] = 1
        # One-sided multiplication matrix ranks are host-only and deliberately
        # omitted: this extension measures annihilation of a seeded sparse set.
        y = x[::-1].copy()
        xy = prod(x, y, p)
        inverse_ok = np.all(prod(x, inverse, p) == one, axis=-1) & np.all(
            prod(inverse, x, p) == one, axis=-1
        )
        record(
            "seeded_sparse_extension",
            p,
            d,
            {
                "samples": args.samples,
                "inverse_products_correct": int(np.sum(inverse_ok)),
                "sampled_annihilations": int(np.sum(np.all(xy == 0, axis=-1))),
            },
            np.all(inverse_ok),
        )
    report["product_calls"] = prod.calls
    report["max_rounding_residual"] = prod.max_rounding_residual


def save(output, report):
    # Output directory was exclusively created by this run; replace only its own report.
    temp = output / "report.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(output / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--precision", choices=("float64", "float32"), default="float64")
    parser.add_argument("--primes", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=6172024)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(p not in (3, 5, 7) for p in args.primes):
        parser.error("supported primes: 3,5,7 (7 needs 5,764,801 octonion squares per form)")
    if (
        any(d not in (4, 8, 16, 32, 64) for d in args.dimensions)
        or args.batch < 1
        or args.samples < 1
    ):
        parser.error("dimensions must be 4,8,16,32,64 and sizes positive")
    # Conservative FP32 bound including split correction; rejects unsafe sizes.
    if 3 * max(8, *args.dimensions) * (max(args.primes) - 1) ** 2 >= 2**24:
        parser.error("integer-exact FP32 bound exceeded")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "paper": PAPER,
        "pdf_sha256": PDF_SHA256,
        "status": "running",
        "provenance": {},
        "records": [],
        "failures": [],
        "parameters": {k: v for k, v in vars(args).items() if k != "output"},
        "arithmetic": "CPU int64 exact; GPU floating integer products, host exact modular reduction",
        "tolerances": {"integer_rounding": 0, "count_residual": 0},
        "host_work": [
            "input generation",
            "modular reduction",
            "counting",
            "quadratic convolution",
            "certificate classification",
        ],
    }
    save(args.output, report)
    start = time.perf_counter()
    code = 0
    try:
        report["provenance"] = provenance()
        investigate(args, report)
        report["status"] = "failed" if report["failures"] else "complete"
        code = int(bool(report["failures"]))
    except Exception as exc:
        # Exception text/tracebacks may contain paths or device identifiers.
        report["status"] = "failed"
        report["failures"].append(
            {
                "exception_type": type(exc).__name__,
                "reason": "run_error_or_missing_gpu_prerequisite",
            }
        )
        code = 1
    finally:
        report["elapsed_seconds"] = time.perf_counter() - start
        save(args.output, report)
        (args.output / "SHA256SUMS").write_text(
            sha(args.output / "report.json") + "  report.json\n"
        )
    print(
        f"{PAPER}: {report['status']}; {len(report['records'])} records; return report.json and SHA256SUMS"
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
