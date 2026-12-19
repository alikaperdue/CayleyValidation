"""Verify the reviewed scientific extract and immutable source snapshots."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    names = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert name not in names and not (root / name).is_symlink()
        names.add(name)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    assert names == {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    evidence = json.loads((root / "evidence.json").read_text())
    for name, digest in evidence["shared_provenance"]["source_sha256"].items():
        source = root / "source" / (name + ".txt")
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, name
    records = evidence["records_common_to_all_runs"]
    expected = []
    for p in (3, 5):
        expected += [("complete_enumeration", p, d) for d in (4, 8)]
        for d in (4, 8, 16, 32, 64):
            expected.append(("host_quadratic_count", p, d))
            if d >= 16:
                expected.append(("unit_zero_divisor_overlap", p, d))
        expected.append(("seeded_sparse_extension", p, 64))
    assert [(r["case"], r["p"], r["dimension"]) for r in records] == expected
    assert all(r["implementation_check_passed"] for r in records)
    runs = evidence["runs"]
    assert [(r["id"], r["parameters"]["mode"], r["parameters"]["precision"]) for r in runs] == [
        ("cpu", "cpu", "float64"),
        ("gpu64", "gpu", "float64"),
        ("gpu32", "gpu", "float32"),
    ]
    for run in runs:
        assert run["status"] == "complete" and not run["failures"]
        assert run["record_count"] == 22 and run["max_rounding_residual"] == 0
    print("Evidence integrity, source snapshots and 66-record scope verified.")


if __name__ == "__main__":
    main()
