"""Audit saved campaign data and publish reviewed evidence without executing experiments."""

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

PAPER_SHA256 = "ce76079127aa037b64d8fcc42f7cf4a5d3f1de35676ec5750cf3d38c218b41e9"

RUNS = {"cpu-f64": "user-cpu-f64", "gpu-f64": "user-gpu-f64", "gpu-f32": "user-gpu-f32"}
ARCHIVE_RUFF = """# Preserve archived measured sources byte-for-byte.
line-length = 100
target-version = "py310"
extend-exclude = ["source"]
[lint]
select = ["E", "W", "F", "I"]
ignore = ["E501"]
[format]
quote-style = "double"
line-ending = "lf"
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(
        path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
    )


def check_manifest(folder):
    entries = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        target = folder / name
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert target.is_file() and not target.is_symlink()
        assert name not in entries and sha(target) == checksum, name
        entries[name] = checksum
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    assert set(entries) == actual
    return entries


def key(row):
    scope = row["scope"]
    cutoff = scope.get("level", scope.get("lower_level", scope.get("index_bits")))
    return row["case"], cutoff, scope.get("sample")


def expected_records(parameters):
    expected = {}
    if parameters["mode"] == "cpu":
        for n in parameters["levels"]:
            for case in (
                "E1_eq4.4",
                "E1_eq1.3_4.8",
                "E2_eq3.3",
                "E2_lemma5_eq4.1",
                "E3_eq5.4",
                "E3_eq5.8",
                "C1_highest_bit_degree",
                "C2_omitted_split_flip",
            ):
                dim = 1 << n
                expected[case, n, None] = (dim - 1) * (dim - 2) if "lemma5" in case else dim * dim
        expected["D1_definition3_printed_XOR", 2, None] = 16
        for n in range(4):
            for case in ("D2_eq5.9_penultimate", "D2_eq5.9_with_bit_factors"):
                expected[case, n, None] = 4 * (1 << (2 * n))
        for bits in parameters["index_bits"]:
            expected["E4_large_index_formula", bits, None] = 12 * parameters["index_samples"]
        for n in range(1, parameters["associator_level"] + 1):
            expected["E5_associator_and_split_invariance", n, None] = 2 * (1 << (3 * n))
    for n in parameters["dense_levels"]:
        for sample in range(parameters["samples"]):
            for case in ("E6_dense_ordinary", "E6_dense_split"):
                expected[case, n, sample] = 1 << n
    return expected


def audit(report, rows):
    assert report["schema"] == "ren-zhao-v1/1" and report["paper_id"] == "2205.07986v1"
    assert report["paper_sha256"] == PAPER_SHA256
    assert report["records"] == len(rows)
    assert report["failed_records"] == sum(not row["passed"] for row in rows)
    assert len({key(row) for row in rows}) == len(rows)
    expected = expected_records(report["parameters"])
    assert all(key(row) in expected and row["comparisons"] == expected[key(row)] for row in rows)
    if report["status"] == "complete":
        assert not report["errors"] and report["failed_records"] == 0
        assert {key(row) for row in rows} == set(expected)
    else:
        assert report["errors"] and report["status"] in ("error", "interrupted")
    for row in rows:
        if row["classification"] == "discrepancy_regression":
            passed = row["mismatches"] > 0
        elif row["classification"] == "negative_control":
            passed = not row["required_detection"] or row["mismatches"] > 0
        else:
            passed = row["mismatches"] == 0
        assert passed == row["passed"]
        if row["case"].startswith("E6"):
            assert row["finite"] and math.isfinite(row["max_residual"])
            assert row["max_residual_over_budget"] <= 1
            assert row["imaginary_residual"] <= row["tolerance"]["max"]
            assert row["scope"]["dimension"] == 1 << row["scope"]["level"]
            assert (
                row["scope"]["seed"] == report["parameters"]["seed"] + 1009 * row["scope"]["level"]
            )
            assert re.fullmatch(r"[0-9a-f]{64}", row["input_sha256"])
            assert re.fullmatch(r"[0-9a-f]{64}", row["rounded_input_sha256"])
    # These data files are already path-free exports. Reject unexpected personal/path metadata.
    assert not re.search(
        r"/home/|/Users/|/tmp/|username|hostname|CUDA_VISIBLE_DEVICES", json.dumps([report, rows])
    )


def summarize(report, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"]].append(row)
    result = dict(
        status=report["status"],
        records=len(rows),
        expected_records=len(expected_records(report["parameters"])),
        measurements_available=bool(rows),
        cases={},
    )
    for case, selected in groups.items():
        record = dict(
            records=len(selected),
            comparisons=sum(row["comparisons"] for row in selected),
            mismatches=sum(row["mismatches"] for row in selected),
        )
        if case.startswith("E6"):
            record.update(
                max_abs_residual=max(row["max_residual"] for row in selected),
                max_residual_over_budget=max(row["max_residual_over_budget"] for row in selected),
                max_relative_error=max(row["relative_max_error"] or 0 for row in selected),
            )
        result["cases"][case] = record
    return result


def publish(input_root, output):
    reviewed = {}
    originals = {}
    for alias, name in RUNS.items():
        folder = input_root / name
        original_manifest = check_manifest(folder)
        report = load(folder / "report.json")
        rows = [
            json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()
        ]
        assert load(folder / "failures.json") == [row for row in rows if not row["passed"]]
        audit(report, rows)
        manifest = report["provenance"]["files"]
        for logical, checksum in manifest.items():
            assert original_manifest["source/" + logical] == checksum
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == report["provenance"]["source_id"]
        reviewed[alias] = report, rows
        originals[alias] = dict(
            report_sha256=sha(folder / "report.json"),
            measurements_sha256=sha(folder / "measurements.jsonl"),
            original_manifest_sha256=sha(folder / "SHA256SUMS"),
        )
    cpu, cpu_rows = reviewed["cpu-f64"]
    gpu, gpu_rows = reviewed["gpu-f64"]
    failed, failed_rows = reviewed["gpu-f32"]
    assert cpu["status"] == gpu["status"] == "complete"
    assert failed["status"] == "error" and not failed_rows
    assert [report["parameters"]["mode"] for report in (cpu, gpu, failed)] == ["cpu", "gpu", "gpu"]
    assert [report["parameters"]["precision"] for report in (cpu, gpu, failed)] == [
        "float64",
        "float64",
        "float32",
    ]
    for other in (gpu, failed):
        assert other["provenance"] == cpu["provenance"]
        assert other["parameters"]["seed"] == cpu["parameters"]["seed"]
        assert other["parameters"]["dense_levels"] == cpu["parameters"]["dense_levels"]
        assert other["parameters"]["samples"] == cpu["parameters"]["samples"]
    assert gpu["gpu"] == failed["gpu"]
    cpu_dense = {key(row): row for row in cpu_rows if row["case"].startswith("E6")}
    for row in gpu_rows:
        counterpart = cpu_dense[key(row)]
        for field in (
            "input_sha256",
            "rounded_input_sha256",
            "max_reference_magnitude",
            "scope",
            "tolerance",
        ):
            assert row[field] == counterpart[field], (key(row), field)
    assert len(cpu_dense) == len(gpu_rows)
    summary = dict(
        schema="ren-zhao-v1-reviewed/1",
        paper_sha256=PAPER_SHA256,
        source_id=cpu["provenance"]["source_id"],
        matched_dense_records=len(gpu_rows),
        fp32_measurements_available=False,
        original_checksums=originals,
        runs={name: summarize(*data) for name, data in reviewed.items()},
    )
    # Mutate only after every input has been audited; never edit raw originals.
    output.mkdir(parents=True, exist_ok=False)
    for alias, name in RUNS.items():
        target = output / alias
        target.mkdir()
        for filename in ("report.json", "measurements.jsonl", "failures.json"):
            shutil.copyfile(input_root / name / filename, target / filename)
    copied = {}
    for logical, checksum in cpu["provenance"]["files"].items():
        # Retain all measured executable/configuration sources; prior prose stays hashed only.
        if logical.endswith(".md"):
            continue
        dest = output / "source" / logical
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(input_root / RUNS["cpu-f64"] / "source" / logical, dest)
        assert sha(dest) == checksum
        copied[logical] = checksum
    summary["archived_executable_sources"] = copied
    summary["archived_prose"] = (
        "Prior prose is identified by hashes in report provenance, not republished."
    )
    (output / "review.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    reviewer = output / "reviewer/review.py"
    reviewer.parent.mkdir()
    shutil.copyfile(Path(__file__), reviewer)
    (output / ".ruff.toml").write_text(ARCHIVE_RUFF)
    (output / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha(p)}  {p.relative_to(output).as_posix()}"
            for p in sorted(output.rglob("*"))
            if p.is_file()
        )
        + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = publish(args.input_root, args.output)
    print(f"Reviewed {result['matched_dense_records']} matched CPU/GPU records; FP32 unavailable")


if __name__ == "__main__":
    main()
