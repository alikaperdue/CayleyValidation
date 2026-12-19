# SPDX-License-Identifier: Apache-2.0
"""Verify recorded scientific measurements on CPU; never execute GPU products."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import CayleyKernel as ck
import numpy as np

from . import experiments as ex
from . import run

FIELDS = (
    "schema_version",
    "protocol",
    "paper",
    "reviewed_pdf_sha256",
    "parameters",
    "status",
    "records",
    "errors",
    "expected_records",
    "record_count",
    "versions",
    "arithmetic",
    "provenance",
    "failed_records",
    "product_calls",
    "gpu",
    "supplied_pdf_sha256",
)


def canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def validate_measurements(report):
    """Regenerate references around saved outputs; playback makes no CK product call."""
    assert report["schema_version"] == 1
    assert report["protocol"] == "bales-periodicity-v3-1"
    assert report["paper"] == run.PAPER_ID
    assert report["reviewed_pdf_sha256"] == run.PDF_SHA256
    if "supplied_pdf_sha256" in report:
        assert report["supplied_pdf_sha256"] == run.PDF_SHA256
    p = report["parameters"]
    records = report["records"]
    assert p["mode"] in ("cpu", "gpu") and p["precision"] in ("float32", "float64")
    assert list(p["families"]) == list(ex.FAMILIES) and list(p["shifts"]) == list(ex.SHIFTS)
    assert report["record_count"] == len(records) == report["expected_records"]
    assert [r["record_id"] for r in records] == list(range(len(records)))
    dense = [r for r in records if r["case"] == "dense-reduced-product"]

    class Playback:
        precision = np.dtype(p["precision"])
        calls = 0

        def multiply(self, a, b, perm):
            item = dense[self.calls]
            self.calls += 1
            assert a.tolist() == item["a"] and b.tolist() == item["b"]
            z = np.asarray(item["actual"], dtype=self.precision)
            assert np.isfinite(z).all() and z.tolist() == item["actual"]
            assert z.shape == a.shape
            return z

    expected = []
    if p["mode"] == "cpu":
        assert p["precision"] == "float64"
        expected.extend(ex.exact_cases(p["max_n"], p["widths"], p["samples"], p["seed"]))
    player = Playback()
    expected.extend(ex.dense_cases(player, p["levels"], p["samples"], p["seed"]))
    assert player.calls == report["product_calls"] == len(dense)
    assert report["arithmetic"]["gpu_product_calls"] == (len(dense) if p["mode"] == "gpu" else 0)
    if p["mode"] == "gpu":
        assert report["gpu"]["kernel_abi"] >= 1
        assert len(report["provenance"]["compiled_kernel_sha256"]) == 64
    stripped = [{k: v for k, v in r.items() if k != "record_id"} for r in records]
    assert stripped == canonical(expected), "saved references, inputs, metrics or coverage disagree"
    assert report["failed_records"] == sum(not r["passed"] for r in records)
    assert report["status"] == ("failed" if report["failed_records"] else "passed")
    assert report["errors"] == []
    return {
        "records": len(records),
        "dense_products": len(dense),
        "cases": dict(Counter(r["case"] for r in records)),
        "comparisons": {
            case: sum(r["comparisons"] for r in records if r["case"] == case)
            for case in sorted({r["case"] for r in records})
        },
        "families": {
            family: {
                "products": len(items := [r for r in dense if r["parameters"]["family"] == family]),
                "max_absolute_error": max(r["residual"] for r in items),
                "max_normalized_error": max(r["normalized_residual"] for r in items),
                "max_budget_fraction": max(
                    r["residual"] / r["tolerance"] if r["tolerance"] else 0 for r in items
                ),
            }
            for family in ex.FAMILIES
        },
    }


def validate_pairing(reports):
    cpu, gpu, fp32 = (reports[name] for name in ("cpu-f64", "gpu-f64", "gpu-f32"))
    assert cpu["parameters"]["mode"] == "cpu"
    assert gpu["parameters"]["mode"] == fp32["parameters"]["mode"] == "gpu"
    assert cpu["parameters"]["precision"] == gpu["parameters"]["precision"] == "float64"
    assert fp32["parameters"]["precision"] == "float32"
    for field in ("seed", "samples", "levels", "widths", "max_n"):
        assert cpu["parameters"][field] == gpu["parameters"][field] == fp32["parameters"][field]
    assert (
        cpu["provenance"]["source_sha256"]
        == gpu["provenance"]["source_sha256"]
        == fp32["provenance"]["source_sha256"]
    )
    assert (
        gpu["provenance"]["compiled_kernel_sha256"] == fp32["provenance"]["compiled_kernel_sha256"]
    )
    assert gpu["gpu"] == fp32["gpu"]
    dense = {
        name: [r for r in report["records"] if r["case"] == "dense-reduced-product"]
        for name, report in reports.items()
    }
    bitwise = rounded = cancellation = 0
    for a, b, c in zip(dense["cpu-f64"], dense["gpu-f64"], dense["gpu-f32"], strict=True):
        assert a["parameters"] == b["parameters"] == c["parameters"]
        assert a["input_sha256"] == b["input_sha256"]
        assert a["exact_output_numerators"] == b["exact_output_numerators"]
        assert a["exact_output_denominator_power2"] == b["exact_output_denominator_power2"]
        bitwise += int(
            np.asarray(a["actual"], dtype="<f8").tobytes()
            == np.asarray(b["actual"], dtype="<f8").tobytes()
        )
        if a["parameters"]["family"] == "scalar-cancellation":
            cancellation += 1  # Each precision generates its own nextafter perturbation.
        else:
            for operand in ("a", "b"):
                assert np.asarray(a[operand], dtype=np.float32).astype(float).tolist() == c[operand]
            rounded += 1
    return {
        "matched_fp64_inputs": len(dense["cpu-f64"]),
        "bitwise_equal_fp64_outputs": bitwise,
        "fp32_rounded_input_pairs": rounded,
        "precision_specific_cancellation_pairs": cancellation,
    }


def check_manifest(folder):
    entries = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        rel = Path(name)
        assert not rel.is_absolute() and ".." not in rel.parts
        path = folder / rel
        assert path.is_file() and not path.is_symlink() and name not in entries
        assert run.digest(path) == sha
        entries[name] = sha
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    assert set(entries) == actual


def publish(sources, output):
    """Public evidence is a whitelisted extract; original reports remain untouched."""
    assert not output.exists(), "refuse to overwrite existing evidence"
    current = run.provenance()["source_sha256"]
    reports, originals, audit = {}, {}, {}
    for label, path in sources.items():
        assert (path.parent / "SHA256SUMS").read_text() == run.digest(path) + "  report.json\n"
        original = json.loads(path.read_text())
        assert all(
            current.get(name) == sha
            for name, sha in original["provenance"]["source_sha256"].items()
        ), "source identities changed"
        audit[label] = validate_measurements(original)
        reports[label] = {k: original[k] for k in FIELDS if k in original}
        originals[label] = run.digest(path)
    pairing = validate_pairing(reports)
    output.mkdir(parents=True, exist_ok=False)
    package = {
        "schema_version": 1,
        "paper": run.PAPER_ID,
        "runs": reports,
        "original_report_sha256": originals,
        "origins": {
            label: "agent CPU preparation" if label == "cpu-wide" else "user returned campaign"
            for label in reports
        },
    }
    (output / "measurements.json").write_text(json.dumps(package, indent=2, allow_nan=False) + "\n")
    kernel = Path(ck.__file__).resolve().parent
    mapping = {
        "companion": Path(__file__).parent,
        "protocol": run.ROOT / "docs/papers" / run.PAPER_ID,
        "validation": run.ROOT,
        "kernel": kernel,
        "kernel-source": kernel.parent,
    }
    identities = reports["cpu-f64"]["provenance"]["source_sha256"]
    assert identities == reports["cpu-wide"]["provenance"]["source_sha256"]
    for name, sha in identities.items():
        prefix, suffix = name.split("/", 1)
        assert (
            prefix in mapping and not Path(suffix).is_absolute() and ".." not in Path(suffix).parts
        )
        source = mapping[prefix] / suffix
        assert run.digest(source) == sha
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    reviewer = output / "source/reviewer/review.py"
    reviewer.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, reviewer)
    shutil.copyfile(run.ROOT / "LICENSE", output / "source/LICENSE")
    audit = {
        "runs": audit,
        "pairing": pairing,
        "reviewer_sha256": run.digest(reviewer),
        "scope": "CPU re-evaluation of references and metrics around stored CPU/GPU outputs; no GPU product execution",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    (output / "README.md").write_text(
        "# Reviewed evidence: 1602.02843v3\n\n"
        "[measurements.json](measurements.json) contains four reviewed runs: the user's matched CPU/GPU FP64/GPU FP32 campaign and the wider CPU preparation scan. "
        "[audit.json](audit.json) records completeness, recomputed references/metrics and CPU/GPU pairing. Original reports are identified by SHA-256, preserved locally unchanged, and excluded from Git. "
        "Local paths, raw transcripts and unrelated environment metadata are excluded.\n\n"
        "`source/` preserves the measured companion, protocol, relevant kernel and validation sources, plus the reviewer and license. "
        "Source identities were checked against each original report before extraction. The archived protocol describes the initial two-stage workflow; current status is in [FINDINGS.md](../../FINDINGS.md). "
        "The [manifest](SHA256SUMS) covers every public evidence file. No PDFs or compiled binaries are included.\n\n"
        "Recheck from the validation root with `.venv/bin/python -m tests.papers.arxiv_1602_02843v3.review --check docs/papers/1602.02843v3/results/reviewed-campaign1`. "
        "This checks hashes, regenerates inputs and exact references, and recalculates errors around the saved outputs using CPU only. It does not rerun GPU measurements.\n"
    )
    write_manifest(output)
    return audit


def write_manifest(output):
    lines = [
        run.digest(p) + "  " + p.relative_to(output).as_posix()
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def check_public(folder):
    check_manifest(folder)
    package = json.loads((folder / "measurements.json").read_text())
    audits = {name: validate_measurements(report) for name, report in package["runs"].items()}
    saved = json.loads((folder / "audit.json").read_text())
    assert audits == saved["runs"]
    assert validate_pairing(package["runs"]) == saved["pairing"]
    assert run.digest(folder / "source/reviewer/review.py") == saved["reviewer_sha256"]
    for report in package["runs"].values():
        for name, sha in report["provenance"]["source_sha256"].items():
            assert run.digest(folder / "source" / name) == sha
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    if args.check:
        audit = check_public(args.check)
    else:
        if not all((args.campaign, args.wide, args.publish)):
            parser.error("supply --check, or --campaign --wide --publish")
        sources = {
            name: args.campaign / name / "report.json" for name in ("cpu-f64", "gpu-f64", "gpu-f32")
        }
        sources["cpu-wide"] = args.wide / "report.json"
        audit = publish(sources, args.publish)
    print(
        f"Verified {sum(r['records'] for r in audit['runs'].values())} records; {audit['pairing']['matched_fp64_inputs']} matched FP64 pairs; no GPU execution"
    )


if __name__ == "__main__":
    main()
