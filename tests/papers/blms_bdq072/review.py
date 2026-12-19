# SPDX-License-Identifier: Apache-2.0
"""Read-only checks of the reviewed bdq072 campaign; performs no GPU operations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .experiments import fingerprint
from .run import PAPER_SHA256

RUNS = ("cpu-f64-seed981", "gpu-f64-seed981", "gpu-f32-seed981-r2")
COUNTS = {
    "frame_rank": 32,
    "fixed_fibre": 8,
    "omission": 1,
    "dimensions": 38,
    "pairwise_control": 1,
}


def audit(evidence):
    for line in (evidence / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        p = evidence / name
        if not p.resolve().is_relative_to(evidence.resolve()):
            raise ValueError("checksum_path_outside_evidence")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, name
    reports = {name: json.loads((evidence / name / "report.json").read_text()) for name in RUNS}
    failed = json.loads((evidence / "gpu-f32-seed981/report.json").read_text())
    assert failed["state"] == "running" and len(failed["records"]) == 40
    baseline = reports[RUNS[0]]
    result = {"complete_records": 0, "failed_checkpoint_records": 40, "runs": {}}
    for name, r in reports.items():
        assert r["schema_version"] == 1 and r["paper"] == "10.1112_blms_bdq072"
        assert r["state"] == "complete" and not r["failures"]
        assert r["provenance"]["reviewed_pdf_sha256"] == PAPER_SHA256
        assert dict(Counter(x["case"] for x in r["records"])) == COUNTS
        assert {x["case"]: x["records"] for x in r["cases"]} == COUNTS
        assert all(x["state"] == "complete" for x in r["cases"])
        expected = dict(baseline["parameters"])
        expected.update(
            backend="gpu" if name.startswith("gpu") else "cpu",
            dtype="float32" if "f32" in name else "float64",
        )
        assert r["parameters"] == expected
        assert r["execution"]["measured_products"] == 12776
        assert r["execution"]["host_construction_products"] == 4168
        assert r["execution"]["compiled_gpu_calls"] == (242 if name.startswith("gpu") else 0)
        stats = []
        delta = 0.0
        for x, ref in zip(r["records"], baseline["records"]):
            assert x["case"] == ref["case"] and all(x["checks"].values())
            m = x["measurements"]
            assert m.get("inputs_sha256") == ref["measurements"].get("inputs_sha256")
            if x["case"] not in ("frame_rank", "fixed_fibre"):
                continue
            assert fingerprint([np.asarray(v) for v in m["frame"]]) == m["inputs_sha256"]
            assert all(x[k] == ref[k] for k in ("rows", "k", "dimension", "sample"))
            d, k = x["dimension"], x["k"]
            assert m["combined"]["rank"] == k * d
            assert m["fibre_dimension"] == (x["rows"] - k) * d
            assert all(v["rank"] == d for v in m["individuals"])
            assert all(v["intersection_dimension"] == 0 for v in m["pairs"])
            for v in [m["combined"], *m["individuals"], *m["pairs"]]:
                s = np.asarray(v["singular_values"])
                assert np.all(np.isfinite(s)) and np.all(s >= 0)
                assert np.all(s[:-1] >= s[1:])
                assert v["rank"] == int(np.count_nonzero(s > v["tolerance"]))
            assert m["frame_orthogonality_residual"] <= m["identity_tolerance"]
            stats.append(m)
            delta = max(
                delta,
                max(
                    abs(a - b)
                    for a, b in zip(
                        m["combined"]["singular_values"],
                        ref["measurements"]["combined"]["singular_values"],
                    )
                ),
            )
        result["complete_records"] += len(r["records"])
        result["runs"][name] = {
            "records": len(r["records"]),
            "max_constraint_residual": max(m["frame_orthogonality_residual"] for m in stats),
            "min_retained_sigma_over_threshold": min(
                m["combined"]["singular_values"][m["combined"]["rank"] - 1]
                / m["combined"]["tolerance"]
                for m in stats
            ),
            "max_combined_spectrum_delta_from_cpu": delta,
        }
    assert reports[RUNS[0]]["provenance"] == reports[RUNS[1]]["provenance"]
    old = baseline["provenance"]["source_sha256"]
    new = reports[RUNS[2]]["provenance"]["source_sha256"]
    for key in old:
        if key.startswith(("kernel/", "kernel-source/")):
            assert new[key] == old[key], key
    # Freeze and compare both measured implementations, including the reporting fix.
    for version, source in (("original", old), ("fp32-retry", new)):
        for name in ("__init__.py", "experiments.py", "run.py", "test_experiments.py"):
            p = evidence / "source" / version / name
            assert hashlib.sha256(p.read_bytes()).hexdigest() == source["validation/" + name]
    for version, source in (("original", old), ("fp32-retry", new)):
        for key, expected_hash in source.items():
            if key.startswith("documentation/"):
                path = evidence / "source" / version / "protocol" / (key.split("/", 1)[1] + ".txt")
            elif key.startswith("kernel-source/"):
                path = evidence / "source/kernel-checkout" / key.split("/", 1)[1]
            elif key.startswith("kernel/") and key.endswith(".py"):
                path = evidence / "source/kernel-checkout/CayleyKernel" / key.split("/", 1)[1]
            elif key.startswith("validation/"):
                relative = key.split("/", 1)[1]
                if "/" not in relative and relative != "pyproject.toml":
                    continue  # Experiment source was checked above.
                path = evidence / "source/validation-support" / relative
            else:
                continue  # Compiled binary is identified by hash, not published.
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, key
    before = (evidence / "source/original/experiments.py").read_text()
    after = (evidence / "source/fp32-retry/experiments.py").read_text()
    assert (
        before.replace(
            '"tolerance": 64 * np.finfo(engine.dtype).eps * 16,',
            '"tolerance": float(64 * np.finfo(engine.dtype).eps * 16),',
        )
        == after
    )
    assert failed["provenance"] == baseline["provenance"]
    assert failed["records"] == reports[RUNS[2]]["records"][:40]
    result["kernel_hashes_match"] = True
    result["reporting_only_source_change_verified"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
