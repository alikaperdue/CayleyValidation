"""Review saved reports without running GPU experiments or changing raw evidence."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .experiments import KINDS, exact_cases, exact_product

RUNS = ("cpu-f64-01", "gpu-f64-01", "gpu-f32-01")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review(folder, validation_root, kernel_root):
    reports = []
    identities = {}
    for name in RUNS:
        root = Path(folder) / name
        report = json.loads((root / "report.json").read_text())
        expected = sha(root / "report.json") + "  report.json\n"
        assert (root / "SHA256SUMS").read_text() == expected, "raw checksum mismatch"
        assert report["schema"] == "bales-v4-stage1-1"
        assert report["paper_id"] == "1707.07318v4"
        assert (
            report["paper_sha256"]
            == "c6d8b6d37f474aa0dcef33397ecb12068302b6101566dd0b6c4ffa800a094fd0"
        )
        assert report["status"] == "complete" and report["failures"] == []
        params = report["parameters"]
        mode, precision = (
            ("cpu", "float64")
            if name.startswith("cpu")
            else ("gpu", "float32" if "f32" in name else "float64")
        )
        assert params == dict(
            mode=mode,
            precision=precision,
            seed=170707318,
            levels=[3, 4, 5],
            samples=8,
            cutoff=64,
            max_bit=6,
        )
        assert report["kernel_leaf_calls"] == 6048
        assert len(report["records"]) == 148
        keys = [(r["case"], r.get("kind"), r.get("level")) for r in report["records"]]
        assert len(set(keys)) == 148
        exact = exact_cases(64, 6)
        assert report["records"][: len(exact)] == exact, "exact paper scan differs"
        assert len(exact) == 52
        for path, digest in report["provenance"]["source_sha256"].items():
            checkout, relative = path.split("/", 1)
            base = validation_root if checkout == "validation" else kernel_root
            assert sha(Path(base) / relative) == digest, "measured source changed: " + path
        if mode == "gpu":
            assert report["execution"]["abi"] >= 1
            assert len(report["execution"]["compiled_library_sha256"]) == 64
        for level in (3, 4, 5):
            for kind in KINDS:
                rows = {
                    r["case"]: r
                    for r in report["records"]
                    if r.get("kind") == kind and r.get("level") == level
                }
                assert set(rows) == {"dense-law", "floating-law", "moufang", "zero-divisor-family"}
                tolerance = (2e-5 if precision == "float32" else 2e-12) * (1 << level)
                for row in rows.values():
                    assert row["dimension"] == 1 << level and row["tolerance"] == tolerance
                for case in ("dense-law", "floating-law"):
                    row = rows[case]
                    assert row["samples"] == 8 and np.isfinite(row["residual"])
                    assert row["status"] == "pass" and 0 <= row["residual"] <= tolerance
                assert rows["dense-law"]["residual"] == 0
                zd = rows["zero-divisor-family"]
                assert zd["count"] == ((1 << (level - 1)) - 1) * ((1 << (level - 1)) - 2)
                assert zd["nonzero_products"] == (
                    0 if kind in ("P1", "P2", "P1T", "P2T") else zd["count"]
                )
                row = rows["moufang"]
                assert row["samples"] == 8
                assert row["nonzero_samples"] == (
                    0 if level == 3 and kind in ("P0", "P3", "P0T", "P3T") else 8
                )
                witness = row["first_witness"]
                if witness:
                    x, y, z = (np.asarray(witness[k], dtype=np.int64) for k in ("x", "y", "z"))
                    k = KINDS.index(kind)
                    m = lambda a, b: exact_product(a, b, k)
                    delta = m(m(x, y), m(z, x)) - m(x, m(m(y, z), x))
                    assert delta.tolist() == witness["residual"]
                    assert int(np.max(np.abs(delta))) == row["max_residual"]
        reports.append(report)
        identities[name] = sha(root / "report.json")
    assert all(r["provenance"] == reports[0]["provenance"] for r in reports)
    assert (
        reports[1]["execution"]["compiled_library_sha256"]
        == reports[2]["execution"]["compiled_library_sha256"]
    )
    assert reports[0]["records"] == reports[1]["records"], "CPU/GPU FP64 measurements differ"
    # FP32 must preserve the integer measurements, including retained witnesses.
    for a, b in zip(reports[0]["records"], reports[2]["records"], strict=True):
        if a["case"] != "floating-law":
            a, b = dict(a), dict(b)
            a.pop("tolerance", None)
            b.pop("tolerance", None)
            assert a == b
    return reports, identities


def publish(raw_root, output, validation_root, kernel_root):
    """Create reviewed extracts and source snapshots, omitting unused helper metadata."""
    reports, identities = review(raw_root, validation_root, kernel_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    needed_support = {
        "gpu_support.py",
        "type_replay.py",
        "comparisons.py",
        "oracles.py",
        "__init__.py",
    }
    keep = lambda label: (
        label.startswith("kernel/")
        or (
            not label.startswith("validation/tests/support/")
            or label.rsplit("/", 1)[-1] in needed_support
        )
    )
    recorded = {
        k: v
        for k, v in reports[0]["provenance"]["source_sha256"].items()
        if keep(k) and k != "kernel/pyproject.toml"
    }
    for name, report in zip(RUNS, reports, strict=True):
        extract = {
            k: report[k]
            for k in (
                "schema",
                "paper_id",
                "paper_sha256",
                "parameters",
                "versions",
                "status",
                "records",
                "failures",
                "kernel_leaf_calls",
            )
        }
        extract["execution"] = {k: v for k, v in report["execution"].items() if k != "host_work"}
        extract["provenance"] = dict(report["provenance"], source_sha256=recorded)
        extract["raw_report_sha256"] = identities[name]
        (output / (name + ".json")).write_text(
            json.dumps(extract, indent=2, allow_nan=False) + "\n"
        )
    supplemental = {}
    for label in recorded:
        checkout, relative = label.split("/", 1)
        source = Path(validation_root if checkout == "validation" else kernel_root) / relative
        dest = output / "source" / label
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
    # Import-only glue not fingerprinted by the measured runner; these are review-time copies.
    for relative in (
        "tests/papers/__init__.py",
        "tests/papers/desktop_batch/__init__.py",
        "tests/papers/arxiv_2608_28176/__init__.py",
        "tests/papers/arxiv_2608_28176/algebra.py",
    ):
        source = Path(validation_root) / relative
        if source.exists():
            dest = output / "source/validation" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(source.read_bytes())
            supplemental["validation/" + relative] = sha(source)
    audit = dict(
        schema="bales-v4-reviewed-baseline-1",
        total_records=444,
        records_per_run=148,
        raw_report_sha256=identities,
        checks="Checksums, source identities, parameters, record completeness, exact scans, CPU/GPU FP64 equality, FP32 integer equality and exact Moufang witnesses verified; no GPU rerun.",
        omitted_packaging_metadata_sha256={
            "kernel/pyproject.toml": reports[0]["provenance"]["source_sha256"][
                "kernel/pyproject.toml"
            ]
        },
        recorded_source_sha256=recorded,
        supplemental_import_only_source_sha256=supplemental,
    )
    (output / "review.json").write_text(json.dumps(audit, indent=2) + "\n")
    return reports


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--kernel-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    publish(args.raw_root, args.output, root, args.kernel_root)
    print("Reviewed three reports and published fresh extracts; finalize README and SHA256SUMS.")


if __name__ == "__main__":
    main()
