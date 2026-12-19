"""Verify the three returned runs and extract public scientific evidence.

Run from the validation Git root. Output must be a fresh directory. Original
reports are read only; source snapshots and deterministic records are retained,
while run timestamps and timings are omitted from the public extracts.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath

RUNS = {"cpu-f64": "campaign-cpu-f64", "gpu-f64": "campaign-gpu-f64", "gpu-f32": "campaign-gpu-f32"}
EXPECTED_SOURCE = "a9014f2aed821675d3dddc85f97e4d454a07b933b99de332edaeafd42ef1f33e"
EXPECTED_PAPER = "11b098adace527d5c7c8c723a09468ccc681a64b8fe24c0390e5bbf22eda2d10"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def review(input_root, output):
    runs = {}
    raw_hashes = {}
    for label, name in RUNS.items():
        folder = input_root / name
        report = folder / "report.json"
        raw_hashes[label] = sha(report)
        assert raw_hashes[label] == (folder / "SHA256SUMS").read_text().split()[0]
        r = json.loads(report.read_text())
        assert r["paper"] == "0704.0112v3" and r["paper_sha256"] == EXPECTED_PAPER
        assert r["paper_verified"] and r["supplied_paper_sha256"] == EXPECTED_PAPER
        assert r["completed"] and r["protocol_success"] and r["errors"] == []
        assert len(r["records"]) == 1555
        assert r["status_counts"] == {"measured": 116, "agreement": 1432, "discrepancy": 7}
        hashes = r["provenance"]["files"]
        canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == EXPECTED_SOURCE
        assert r["provenance"]["source_id"] == EXPECTED_SOURCE
        for key, value in hashes.items():
            rel = PurePosixPath(key)
            assert not rel.is_absolute() and ".." not in rel.parts
            assert sha(folder / "source" / key) == value
        expected_mode = "cpu" if label == "cpu-f64" else "gpu"
        expected_precision = "float32" if label == "gpu-f32" else "float64"
        assert r["parameters"] == dict(
            mode=expected_mode,
            precision=expected_precision,
            max_level=7,
            count_max=9,
            dense_max=7,
            samples=2,
            seed=7040112,
        )
        if expected_mode == "gpu":
            assert r["gpu"]["kernel_abi"] == 5 and len(r["gpu"]["library_sha256"]) == 64
        runs[label] = r
    reference = runs["cpu-f64"]
    for label in ("gpu-f64", "gpu-f32"):
        r = runs[label]
        assert r["provenance"] == reference["provenance"]
        for a, b in zip(reference["records"], r["records"]):
            assert {k: v for k, v in a.items() if k != "tolerance"} == {
                k: v for k, v in b.items() if k != "tolerance"
            }
    assert runs["gpu-f64"]["gpu"] == runs["gpu-f32"]["gpu"]
    # Verify scientific coverage independently of terminal completion lines.
    records = reference["records"]
    census = [r for r in records if r["case"] == "table-census"]
    dense = [r for r in records if r["case"].startswith("dense-")]
    assert sum(r["data"]["ordered_cells"] for r in census) == 273264
    assert len(dense) == 1176 and all(r["residual"] == 0 for r in dense)
    assert {r["data"]["order"] for r in dense} == {"ab", "ba"}
    assert {(r["data"]["row_slope"], r["data"]["slope"]) for r in dense} == {
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    }
    assert any(r["data"]["perturbation"] and r["data"]["product_linf"] > 0 for r in dense)
    assert all(r["residual"] <= r["tolerance"] for r in dense)
    output.mkdir(parents=True, exist_ok=False)
    for label, r in runs.items():
        reviewed = {
            key: r[key]
            for key in (
                "schema",
                "paper",
                "paper_sha256",
                "paper_verified",
                "parameters",
                "provenance",
                "host_work",
                "device_work",
                "parenthesization",
                "records",
                "status_counts",
                "completed",
                "protocol_success",
            )
        }
        reviewed["raw_report_sha256"] = raw_hashes[label]
        reviewed["extraction"] = (
            "Deterministic scientific records and necessary provenance; timestamps/timings omitted."
        )
        if "gpu" in r:
            reviewed["gpu"] = r["gpu"]
        encoded = json.dumps(reviewed)
        assert not any(token in encoded for token in ("/home/", "/tmp/", "hostname", "UUID"))
        write_json(output / (label + ".json"), reviewed)
    for key in reference["provenance"]["files"]:
        dest = output / "source" / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(input_root / RUNS["cpu-f64"] / "source" / key, dest)
    comparison = {
        "raw_report_sha256": raw_hashes,
        "source_id": EXPECTED_SOURCE,
        "records_per_run": 1555,
        "host_records_per_run": 379,
        "dense_records_per_run": 1176,
        "unique_dense_fixtures": 1176,
        "total_dense_measurements": 3528,
        "dense_max_residual_all_modes": 0,
        "ordered_census_cells": 273264,
        "matching": "Every record except precision-dependent tolerance equals CPU FP64; no timing comparison.",
        "independence": "Host exact analysis repeats in GPU reports; it is not independent device evidence.",
    }
    write_json(output / "comparison.json", comparison)
    (output / "README.md").write_text(
        "# Reviewed campaign evidence\n\n"
        "Three complete returned reports were checksum- and source-verified. "
        "These are scientific extracts, not terminal transcripts. Original local reports remain unchanged.\n\n"
        "- [CPU FP64](cpu-f64.json)\n- [GPU FP64](gpu-f64.json)\n- [GPU FP32](gpu-f32.json)\n"
        "- [Matched-run comparison](comparison.json)\n- [Artifact checksums](SHA256SUMS)\n\n"
        "Each JSON retains the original record order; zero-based record positions can be used as locators. "
        "The source hash manifest in each extract identifies the common files under `source/`. "
        "Original report hashes are in `comparison.json`; extracted-file hashes are in `SHA256SUMS`.\n\n"
        "Run `sha256sum -c SHA256SUMS` here. "
        "Extraction can be repeated from the Git root with "
        "`python docs/papers/0704.0112v3/review_evidence.py --input validation-output/0704.0112v3 "
        "--output validation-output/0704.0112v3/review-replay1`. Compare JSON/source checksums. "
        "The output path must be fresh.\n\n"
        "GPU products used an NVIDIA GeForce RTX 5070 Ti and compiled kernel ABI 5. "
        "All recipe, graph and exact-cell work remained on the host. "
        "The three runs contain 3,528 dense product measurements of 1,176 matched fixtures, "
        "not 3,528 distinct fixtures. Seven scientific discrepancies per report remain distinct "
        "from protocol success. See [findings](../../FINDINGS.md) for their interpretation.\n"
    )
    paths = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.relative_to(output).as_posix() + "\n" for p in paths)
    )
    print("Verified three complete matching runs; extracted 4,665 scientific records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    review(args.input, args.output)
