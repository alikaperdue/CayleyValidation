"""Fresh, sanitized experiment reports. GPU mode is explicit and requires hardware."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from . import model as m

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
PAPER_SHA256 = "11b098adace527d5c7c8c723a09468ccc681a64b8fe24c0390e5bbf22eda2d10"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or Path(result.stdout.strip()).resolve() != root.resolve():
        return None
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def snapshot(output):
    kernel = Path(ck.__file__).resolve().parent
    sources = [
        (p, "validation/" + p.relative_to(ROOT).as_posix()) for p in sorted(PACKAGE.glob("*.py"))
    ]
    sources += [
        (ROOT / "tests/__init__.py", "validation/tests/__init__.py"),
        (ROOT / "pyproject.toml", "validation/pyproject.toml"),
    ]
    sources += [(p, "kernel/CayleyKernel/" + p.name) for p in sorted(kernel.glob("*.py"))]
    for rel in ("cuda/cuda_kernel.cu", "cuda/amd_kernel.cu", "Makefile", "pyproject.toml"):
        p = kernel.parent / rel
        if p.is_file():
            sources.append((p, "kernel/" + rel))
    sources += [
        (p, "kernel/rust/src/" + p.name) for p in sorted((kernel.parent / "rust/src").glob("*.rs"))
    ]
    hashes = {}
    for source, label in sources:
        target = output / "source" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[label] = digest(target)
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    provenance = {
        "source_id": hashlib.sha256(canonical).hexdigest(),
        "files": hashes,
        "validation_revision": revision(ROOT),
        "kernel_revision": revision(kernel.parent),
        "kernel_version": ck.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_backend": ck.cpu_backend(),
    }
    if ck.cpu_backend() == "rust":
        import cayley_kernel_rust

        provenance["cpu_extension_sha256"] = digest(Path(cayley_kernel_rust.__file__))
    return provenance


def record(records, case, claim, residual, tolerance=0, data=None, investigation=False):
    residual = float(residual)
    if not np.isfinite(residual) or residual > tolerance:
        status = "discrepancy" if investigation else "failed"
    else:
        status = "agreement"
    records.append(
        {
            "case": case,
            "claim": claim,
            "status": status,
            "residual": residual,
            "tolerance": tolerance,
            "data": data or {},
        }
    )


def exact_experiments(args, records):
    # Exhaustive finite audit of each legal strut constant and ordered cell.
    for n in range(4, args.max_level + 1):
        g = 1 << (n - 1)
        for s in range(1, g):
            ll = m.labels(n, s)
            filled = 0
            mismatch = [0, 0]
            witnesses = [[], []]
            degrees = Counter()
            for r in ll:
                degree = 0
                for c in ll:
                    value = m.cell(n, s, r, c)
                    filled += bool(value)
                    degree += bool(value)
                    if s > 8 and s & (s - 1):
                        for k in (0, 1):
                            if m.recipe(s, r, c, bool(k)) != bool(value):
                                mismatch[k] += 1
                                if len(witnesses[k]) < 3:
                                    witnesses[k].append(m.witness(n, s, r, c))
                degrees[degree] += 1
            data = {
                "N": n,
                "dimension": 1 << n,
                "S": s,
                "ordered_cells": len(ll) ** 2,
                "filled_cells": filled,
                "degree_histogram": dict(degrees),
                "edge_count_divided_by_12": filled / 24,
            }
            record(
                records,
                "table-census",
                "pp5-6: directed cell counts and finite degrees",
                0,
                data=data,
            )
            records[-1]["status"] = "measured"
            if n == 6 and 25 <= s <= 31:
                record(
                    records,
                    "chingon-band-count",
                    "p21: 23 Box-Kites for S=25..31",
                    abs(filled - 24 * 23),
                    data={**data, "expected_box_kites": 23},
                )
            if s <= 8 or s & (s - 1) == 0:
                expected = 4 * (g // 2 - 1) * (g // 2 - 2)
                record(
                    records,
                    "full-table-control",
                    "pp5-6 full-table count",
                    abs(filled - expected),
                    data={**data, "expected_filled": expected},
                )
            else:
                for k, name in enumerate(("literal", "proposed")):
                    record(
                        records,
                        "recipe-" + name,
                        "pp25-26 preparation and cookbook",
                        mismatch[k],
                        investigation=True,
                        data={
                            **data,
                            "high_bits": m.high_bits(s, bool(k)),
                            "disagreeing_cells": mismatch[k],
                            "witnesses": witnesses[k],
                        },
                    )
    for n in range(5, args.max_level + 1):
        g = 1 << (n - 2)
        for s in range(g + 1, min(g + 9, 2 * g)):
            ll = m.labels(n, s)
            bad = filled = 0
            for r in ll:
                for c in ll:
                    actual = bool(m.cell(n, s, r, c))
                    expected = (
                        r != c and (r ^ c) != s and any(x in (g, s % g) for x in (r, c, r ^ c))
                    )
                    bad += actual != expected
                    filled += actual
            record(
                records,
                "singleton-rule",
                "Theorem14 p19 maximal singleton high bit",
                bad + abs(filled - 6 * (2 * g - 4)),
                data={
                    "N": n,
                    "S": s,
                    "ordered_cells": len(ll) ** 2,
                    "filled_cells": filled,
                    "expected_filled": 6 * (2 * g - 4),
                },
            )
    for n in range(5, args.count_max + 1):
        ll = m.labels(n, 15)
        filled = sum(bool(m.cell(n, 15, r, c)) for r in ll for c in ll)
        mu = (1 << (n - 4)) - 1
        omega = 24 * mu * (mu + 1)
        delta = 24 * ((1 << (n - 3)) - 1) * ((1 << (n - 3)) - 2) // 6
        expected = m.whorf_count(n)
        data = {
            "N": n,
            "S": 15,
            "ordered_cells": len(ll) ** 2,
            "filled_cells": filled,
            "omega_cells": omega,
            "delta_cells": delta,
            "count_formula": expected,
            "density": filled / len(ll) ** 2,
            "gap_to_5_over_8": 5 / 8 - filled / len(ll) ** 2,
        }
        record(
            records,
            "whorf-count",
            "p17 final integer formula interpreted as Box-Kites",
            abs(filled - 24 * expected),
            data=data,
        )
        record(
            records,
            "printed-units",
            "p17 literal BK = omega + delta (units audit)",
            abs(omega + delta - expected),
            investigation=True,
            data=data,
        )
    for n, s in ((4, 1), (5, 15), (6, 15), (6, 25), (7, 57)):
        if n > args.max_level:
            continue
        boxes, multiplicity = m.graph(n, s)
        record(
            records,
            "box-partition",
            "pp5-6 each edge in one XOR-sail Box-Kite",
            sum(v != 1 for v in multiplicity.values()),
            data={
                "N": n,
                "S": s,
                "boxes": boxes,
                "edges": len(multiplicity),
                "edge_multiplicity_histogram": dict(Counter(multiplicity.values())),
            },
        )
    for n in range(5, args.max_level + 1):
        for s in (9, 15, 17, 24, 25, 31, 48, 57, 73):
            if s >= (1 << (n - 1)):
                continue
            g = 1 << (n - 1)  # old G = new g
            ll = m.labels(n, s)
            bad = Counter()
            categories = Counter()
            for r in ll:
                for c in ll:
                    old = m.cell(n, s, r, c)
                    bad["central"] += m.cell(n + 1, s, g + r, g + c) != old
                    bad["corners"] += m.cell(n + 1, s, r, c) != old
                    if old:
                        wanted = (1 if old > 0 else -1) * (g + abs(old))
                        kind = "filled"
                    elif r == c:
                        wanted, kind = -g, "main_diagonal"
                    elif r ^ c == s:
                        wanted, kind = g + s, "strut_diagonal"
                    else:
                        wanted, kind = 0, "rule_hidden"
                    categories[kind] += 1
                    bad["shutter_row"] += m.cell(n + 1, s, g + r, c) != wanted
                    bad["shutter_column"] += m.cell(n + 1, s, r, g + c) != wanted
            record(
                records,
                "recursion",
                "Theorems11-13 pp7-16 signed entries and blanks",
                sum(bad.values()),
                data={
                    "N": n,
                    "new_N": n + 1,
                    "S": s,
                    "cells_per_comparison": len(ll) ** 2,
                    "mismatches": dict(bad),
                    "categories": dict(categories),
                },
            )
    for n, s, bit, bit2 in ((6, 1, 8, 16), (7, 1, 8, 32), (8, 9, 16, 64)):
        if n > args.max_level + 1:
            continue
        count = bad = 0
        for r in range(1, bit):
            for c in range(1, bit):
                if r == s or c == s or not m.cell(n, s, r, c):
                    continue
                count += 1
                bad += bool(m.cell(n, s + bit, r, c))
                bad += not bool(m.cell(n, s + bit + bit2, r, c))
        record(
            records,
            "restricted-toggle",
            "Theorems15-16 pp21-23 labels below added bit",
            bad if count else 1,
            data={"N": n, "S": s, "bits": [bit, bit2], "initial_filled_cells": count},
        )
    before, after = m.witness(5, 1, 2, 8), m.witness(5, 9, 2, 8)
    record(
        records,
        "unrestricted-toggle",
        "Theorem15 p21 unrestricted off-switch wording",
        int(bool(before["signed_cell"]) and bool(after["signed_cell"])),
        investigation=True,
        data={"before": before, "after": after, "scope": "column equals the added bit"},
    )


def dense_experiments(args, records, runtime):
    rng = np.random.default_rng(args.seed)
    for n, s in ((4, 1), (5, 15), (6, 25), (7, 48), (7, 57), (8, 73), (9, 73)):
        if n > args.dense_max:
            continue
        groups = {}
        for r in m.labels(n, s):
            for c in m.labels(n, s):
                value = m.cell(n, s, r, c)
                kind = (
                    ("marked" if value < 0 else "unmarked")
                    if value
                    else (
                        "main_diagonal" if r == c else "strut_diagonal" if r ^ c == s else "hidden"
                    )
                )
                groups.setdefault(kind, []).append((r, c))
        # Include one literal recipe discrepancy independently of random sampling.
        differences = [
            (r, c)
            for pairs in groups.values()
            for r, c in pairs
            if s > 8 and m.recipe(s, r, c) != bool(m.cell(n, s, r, c))
        ]
        if differences:
            groups["literal_discrepancy"] = differences[:1]
        for kind, pairs in sorted(groups.items()):
            chosen = rng.choice(len(pairs), size=min(args.samples, len(pairs)), replace=False)
            rows, aa, bb, expected = [], [], [], []
            for index in chosen:
                r, c = pairs[int(index)]
                for row_slope, slope in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    # Integer fixtures, scaled dyadic fixtures, and a controlled slope perturbation.
                    for scale_a, scale_b, perturb in (
                        (1.0, 1.0, 0.0),
                        (0.125, -2.0, 0.0),
                        (1.0, 1.0, 2.0**-10),
                    ):
                        a, b = m.dyad(n, s, r, row_slope), m.dyad(n, s, c, slope)
                        b[max(b)] += perturb
                        a = {i: x * scale_a for i, x in a.items()}
                        b = {i: x * scale_b for i, x in b.items()}
                        for left, right, order in ((a, b, "ab"), (b, a, "ba")):
                            av, bv, ev = (np.zeros(1 << n, dtype=args.precision) for _ in range(3))
                            for i, x in left.items():
                                av[i] = x
                            for i, x in right.items():
                                bv[i] = x
                            # Dyadic values make the sparse host assembly exact in both precisions.
                            for i, x in m.product(left, right).items():
                                ev[i] = x
                            aa.append(av)
                            bb.append(bv)
                            expected.append(ev)
                            rows.append(
                                {
                                    "r": r,
                                    "c": c,
                                    "row_slope": row_slope,
                                    "slope": slope,
                                    "order": order,
                                    "scales": [scale_a, scale_b],
                                    "perturbation": perturb,
                                }
                            )
            a_batch, b_batch, target = np.asarray(aa), np.asarray(bb), np.asarray(expected)
            start = time.perf_counter()
            if args.mode == "cpu":
                actual = np.asarray([ck.cpu_multiply(a, b) for a, b in zip(a_batch, b_batch)])
            else:
                cp = ck.cp
                actual = cp.asnumpy(ck.multiply(cp.asarray(a_batch), cp.asarray(b_batch)))
                cp.cuda.runtime.deviceSynchronize()
            eps = np.finfo(args.precision).eps
            for row, a, b, observed, wanted in zip(rows, a_batch, b_batch, actual, target):
                residual = float(np.max(np.abs(observed.astype(np.float64) - wanted)))
                tolerance = float(32 * eps * max(1.0, np.sum(np.abs(a)) * np.sum(np.abs(b))))
                sparse_observed = {str(i): float(x) for i, x in enumerate(observed) if x}
                record(
                    records,
                    "dense-" + kind,
                    "pp3-5 dyad products, both orders, slopes and controls",
                    residual,
                    tolerance,
                    data={
                        "N": n,
                        "S": s,
                        "dimension": 1 << n,
                        **row,
                        "actual_nonzero": sparse_observed,
                        "expected_nonzero": {str(i): float(x) for i, x in enumerate(wanted) if x},
                        "exact_zero": bool(np.all(observed == 0)),
                        "product_linf": float(np.max(np.abs(observed))),
                        "literal_filled": m.recipe(s, row["r"], row["c"]),
                        "proposed_filled": m.recipe(s, row["r"], row["c"], True),
                    },
                )
            runtime.append(
                {
                    "N": n,
                    "S": s,
                    "category": kind,
                    "products": len(rows),
                    "elapsed_seconds_including_transfer": time.perf_counter() - start,
                }
            )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    p.add_argument("--precision", choices=("float64", "float32"), default="float64")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--paper", type=Path)
    p.add_argument("--max-level", type=int, default=7, help="exhaustive tables N=4..this")
    p.add_argument("--count-max", type=int, default=9, help="S15 full table counts N=5..this")
    p.add_argument("--dense-max", type=int, default=7)
    p.add_argument("--samples", type=int, default=2, help="cells per dense category")
    p.add_argument("--seed", type=int, default=7040112)
    return p


def json_safe(value):
    """Retain nonfinite numerical failures as explicit JSON strings."""
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 4 <= args.max_level <= 8 or not 5 <= args.count_max <= 10:
        p.error("require max-level in [4,8], count-max in [5,10]")
    if not 4 <= args.dense_max <= 9 or not 1 <= args.samples <= 64 or args.seed < 0:
        p.error("require dense-max in [4,9], samples in [1,64], seed>=0")
    if args.mode == "cpu" and args.precision != "float64":
        p.error("ck.cpu_multiply uses float64; use GPU for the float32 scan")
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "validation-output").resolve()):
        p.error("output must be a fresh directory under validation-output/")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error("output already exists; choose a fresh directory")
    # From here, initialization and experiment failures always leave a report.
    report = {
        "schema": 1,
        "paper": "0704.0112v3",
        "paper_sha256": PAPER_SHA256,
        "paper_verified": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {k: v for k, v in vars(args).items() if k not in ("output", "paper")},
        "records": [],
        "runtime": [],
        "errors": [],
        "completed": False,
        "host_work": "all exact tables, recipes, RNG, sparse references, metrics and graph enumeration",
        "device_work": "dense dyad products only" if args.mode == "gpu" else "none",
        "parenthesization": "each dyad product is (sum of two basis terms)*(sum of two basis terms)",
    }
    exit_code = 1
    phase = "source_snapshot"
    try:
        report["provenance"] = snapshot(output)
        phase = "paper_verification"
        if args.paper:
            observed_hash = digest(args.paper)
            report["supplied_paper_sha256"] = observed_hash
            if observed_hash != PAPER_SHA256:
                raise ValueError("paper SHA256 differs from reviewed version")
            report["paper_verified"] = True
        phase = "backend_initialization"
        if args.mode == "gpu":
            if ck.cp is None or not ck.loaded():
                raise RuntimeError("GPU mode requires CuPy and the compiled CayleyKernel library")
            cp = ck.cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("GPU mode requires an available device")
            properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
            name = properties["name"]
            report["gpu"] = {
                "name": name.decode() if isinstance(name, bytes) else name,
                "cupy": cp.__version__,
                "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
                "driver_version": cp.cuda.runtime.driverGetVersion(),
                "compute_capability": [properties["major"], properties["minor"]],
                "kernel_abi": ck.abi_version(),
                "library_sha256": digest(Path(ck.library_path())),
            }
        phase = "exact_experiments"
        exact_experiments(args, report["records"])
        phase = "dense_experiments"
        dense_experiments(args, report["records"], report["runtime"])
        report["completed"] = True
        report["status_counts"] = dict(Counter(row["status"] for row in report["records"]))
        exit_code = int(bool(report["status_counts"].get("failed")))
    except Exception as exc:
        # Avoid traceback paths, environment values and device identifiers in reports.
        report["errors"].append(
            {
                "type": type(exc).__name__,
                "phase": phase,
                "message": "Run failed; inspect the local terminal for details.",
            }
        )
        print(f"Run failed during {phase} ({type(exc).__name__}): {exc}")
    finally:
        report["protocol_success"] = exit_code == 0
        report_path = output / "report.json"
        report_path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
        (output / "SHA256SUMS").write_text(digest(report_path) + "  report.json\n")
    print(
        f"records={len(report['records'])} completed={report['completed']} protocol_success={exit_code == 0}"
    )
    print("Scientific discrepancies are recorded separately from protocol failures.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
