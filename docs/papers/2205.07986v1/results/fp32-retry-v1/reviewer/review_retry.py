"""Review the FP32 retry against retained FP64 evidence without executing experiments."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

try:
    from .review import ARCHIVE_RUFF, audit, check_manifest, key, load, sha, summarize
except ImportError:  # Standalone frozen reviewer beside its copied review.py.
    sys.dont_write_bytecode = True  # Do not create a cache inside immutable public evidence.
    from review import ARCHIVE_RUFF, audit, check_manifest, key, load, sha, summarize

MODULE = "validation/tests/papers/arxiv_2205_07986v1/"


def read_rows(folder):
    return [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]


def audit_retry(report, rows, cpu, cpu_rows, gpu, gpu_rows, old_experiment, new_experiment):
    audit(report, rows)
    audit(cpu, cpu_rows)
    audit(gpu, gpu_rows)
    assert report["status"] == "complete" and report["parameters"]["mode"] == "gpu"
    assert report["parameters"]["precision"] == "float32"
    assert cpu["parameters"]["precision"] == gpu["parameters"]["precision"] == "float64"
    for baseline in (cpu, gpu):
        for field in ("seed", "samples", "dense_levels"):
            assert report["parameters"][field] == baseline["parameters"][field]
        for field in ("python", "versions", "host_arithmetic"):
            assert report[field] == baseline[field]
        for field in ("kernel_revision", "validation_revision"):
            assert report["provenance"][field] == baseline["provenance"][field]
    assert report["gpu"] == gpu["gpu"]
    old_files, new_files = gpu["provenance"]["files"], report["provenance"]["files"]
    assert {k: v for k, v in old_files.items() if k.startswith("kernel/")} == {
        k: v for k, v in new_files.items() if k.startswith("kernel/")
    }
    for name in ("run.py", "__init__.py"):
        assert old_files[MODULE + name] == new_files[MODULE + name]
    assert old_files["validation/pyproject.toml"] == new_files["validation/pyproject.toml"]
    assert hashlib.sha256(old_experiment).hexdigest() == old_files[MODULE + "experiments.py"]
    assert hashlib.sha256(new_experiment).hexdigest() == new_files[MODULE + "experiments.py"]
    before, after = b"eps = np.finfo(dtype).eps", b"eps = float(np.finfo(dtype).eps)"
    assert old_experiment.count(before) == 1
    assert old_experiment.replace(before, after) == new_experiment
    # Other changed code is restricted to audit and regression-test helpers, not product calculations.
    changed = {
        k: dict(before=old_files.get(k), after=new_files.get(k))
        for k in sorted(set(old_files) | set(new_files))
        if old_files.get(k) != new_files.get(k)
    }
    for name in changed:
        assert name.endswith(".md") or name in {
            MODULE + p
            for p in ("experiments.py", "review.py", "test_companion.py", "test_evidence.py")
        }
    cpu_dense = {key(row): row for row in cpu_rows if row["case"].startswith("E6")}
    gpu_dense = {key(row): row for row in gpu_rows}
    assert len(rows) == len(cpu_dense) == len(gpu_dense)
    for row in rows:
        for baseline in (cpu_dense[key(row)], gpu_dense[key(row)]):
            assert row["scope"] == baseline["scope"]
            assert row["input_sha256"] == baseline["input_sha256"]
            assert row["tolerance"]["eps"] == 2.0**-23
            assert baseline["tolerance"]["eps"] == 2.0**-52
    return dict(
        matched_dense_records=len(rows),
        source_changes=changed,
        experiment_change="Only epsilon conversion to Python float; paper formulas and products unchanged.",
        pairing="Original float64 input hashes match; precision-rounded inputs and reference values may differ.",
    )


def publish(retry, baseline, output):
    original_manifest = check_manifest(retry)
    baseline_manifest = check_manifest(baseline)
    report, rows = load(retry / "report.json"), read_rows(retry)
    assert load(retry / "failures.json") == []
    files = report["provenance"]["files"]
    for logical, checksum in files.items():
        assert original_manifest["source/" + logical] == checksum
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == report["provenance"]["source_id"]
    cpu, gpu = load(baseline / "cpu-f64/report.json"), load(baseline / "gpu-f64/report.json")
    cpu_rows, gpu_rows = read_rows(baseline / "cpu-f64"), read_rows(baseline / "gpu-f64")
    bridge = audit_retry(
        report,
        rows,
        cpu,
        cpu_rows,
        gpu,
        gpu_rows,
        (baseline / "source" / (MODULE + "experiments.py")).read_bytes(),
        (retry / "source" / (MODULE + "experiments.py")).read_bytes(),
    )
    result = dict(
        schema="ren-zhao-v1-fp32-retry/1",
        paper_sha256=report["paper_sha256"],
        source_id=report["provenance"]["source_id"],
        baseline_source_id=gpu["provenance"]["source_id"],
        baseline_manifest_sha256=sha(baseline / "SHA256SUMS"),
        original_manifest_sha256=sha(retry / "SHA256SUMS"),
        report_sha256=sha(retry / "report.json"),
        measurements_sha256=sha(retry / "measurements.jsonl"),
        run=summarize(report, rows),
        source_bridge=bridge,
        baseline_report_sha256={
            name: baseline_manifest[name + "/report.json"]
            for name in ("cpu-f64", "gpu-f64", "gpu-f32")
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    for filename in ("report.json", "measurements.jsonl", "failures.json"):
        shutil.copyfile(retry / filename, output / filename)
    copied = {}
    for logical, checksum in files.items():
        if logical.endswith(".md"):
            continue
        target = output / "source" / logical
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(retry / "source" / logical, target)
        copied[logical] = checksum
    result["archived_executable_sources"] = copied
    (output / "review.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    reviewer = output / "reviewer"
    reviewer.mkdir()
    shutil.copyfile(Path(__file__), reviewer / "review_retry.py")
    shutil.copyfile(Path(__file__).with_name("review.py"), reviewer / "review.py")
    (output / ".ruff.toml").write_text(ARCHIVE_RUFF)
    (output / "SHA256SUMS").write_text(
        "\n".join(
            f"{sha(path)}  {path.relative_to(output).as_posix()}"
            for path in sorted(output.rglob("*"))
            if path.is_file()
        )
        + "\n"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = publish(args.retry, args.baseline, args.output)
    print(f"Reviewed {result['source_bridge']['matched_dense_records']} matched FP32 retry records")


if __name__ == "__main__":
    main()
