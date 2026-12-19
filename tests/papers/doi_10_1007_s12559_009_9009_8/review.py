# SPDX-License-Identifier: Apache-2.0
"""Audit original reports and publish reviewed extracts; never modify raw evidence."""

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .run import PDF_SHA256, ROOT

PAPER = "10.1007_s12559-009-9009-8"
TAGS = ("cpu64", "cpu32", "gpu64", "gpu32")
PACK = ROOT / "docs/papers" / PAPER / "results/reviewed-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def check_manifest(folder):
    manifest = load(folder / "SHA256SUMS.json")
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.json"
    }
    require(set(manifest) == actual, "manifest completeness")
    for name, digest in manifest.items():
        path = folder / name
        require(
            not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe manifest path"
        )
        require(not path.is_symlink() and sha(path) == digest, "file checksum: " + name)
    return manifest


def validate_report(report):
    require(report["status"] == "complete" and report["failures"] == [], "run incomplete")
    require(report["reviewed_pdf_sha256"] == PDF_SHA256, "reviewed PDF identity")
    p = report["parameters"]
    require(
        p
        == dict(
            mode=p["mode"],
            precision=p["precision"],
            seed=9009,
            trials=32,
            dimensions=[256, 1024, 10000],
            cd_dimensions=[4, 8, 16, 32, 64],
        ),
        "baseline parameters",
    )
    require(len(report["records"]) == report["expected_records"] == 49, "record count")
    rows = report["records"]
    counts = Counter(r["case"] for r in rows)
    require(
        counts
        == dict(
            paths=5,
            binomial_tail=2,
            middle_shell=1,
            permutation_probability=1,
            noise=3,
            binding=3,
            analogy_and_normalization=3,
            record_retrieval=9,
            inference=9,
            random_indexing=3,
            cd_binding_extension=10,
        ),
        "case completeness",
    )
    require(all(r["check"] is True for r in rows), "implementation diagnostics")
    expected = {(n, load) for n in p["dimensions"] for load in (3, 9, 31)}
    require(
        {(r["dimension"], r["load"]) for r in rows if r["case"] == "record_retrieval"} == expected,
        "load coverage",
    )
    require(
        {(r["dimension"], r["examples"]) for r in rows if r["case"] == "inference"}
        == {(n, e) for n in p["dimensions"] for e in (1, 4, 16)},
        "inference coverage",
    )
    require(
        {(r["dimension"], r["role_kind"]) for r in rows if r["case"] == "cd_binding_extension"}
        == {(n, role) for n in p["cd_dimensions"] for role in ("basis", "dense")},
        "CD application coverage",
    )
    for case in ("noise", "binding", "analogy_and_normalization", "random_indexing"):
        require(
            {r["dimension"] for r in rows if r["case"] == case} == set(p["dimensions"]),
            "HDC dimension coverage",
        )
    require(
        {r["k"] for r in rows if r["case"] == "paths"} == {1, 2, 3, 4, 6}, "path distance coverage"
    )
    require(
        {r["maximum_distance"] for r in rows if r["case"] == "binomial_tail"} == {4759, 4699},
        "strict tail endpoints",
    )
    if p["mode"] == "gpu":
        require("device" in report and "cupy" in report["versions"], "GPU provenance")
        require(
            report["execution"]["cd_products"] == "CK.multiply compiled GPU", "device product path"
        )
        require(report["provenance"]["compiled_library_sha256"] is not None, "native identity")


def pairing(reports):
    anchor = reports["cpu64"]
    result = {}
    for tag, report in reports.items():
        validate_report(report)
        require(report["parameters"]["mode"] == tag[:3], "mode label")
        require(
            report["parameters"]["precision"] == ("float64" if tag.endswith("64") else "float32"),
            "precision label",
        )
        require(
            report["provenance"]["sources"] == anchor["provenance"]["sources"], "source pairing"
        )
        for field in (
            "kernel_revision",
            "compiled_library_sha256",
            "kernel_abi",
            "validation_revision",
        ):
            require(report["provenance"][field] == anchor["provenance"][field], "version pairing")
    for left, right in (("cpu64", "gpu64"), ("cpu32", "gpu32")):
        differences = []
        for i, (a, b) in enumerate(zip(reports[left]["records"], reports[right]["records"])):
            require(a.keys() == b.keys(), "record field pairing")
            for key in a:
                if isinstance(a[key], (int, float)) and not isinstance(a[key], bool):
                    delta = abs(a[key] - b[key])
                    if delta:
                        differences.append(
                            dict(
                                record=i,
                                case=a["case"],
                                dimension=a.get("dimension"),
                                field=key,
                                absolute_difference=delta,
                            )
                        )
                        budget = 5e-12 if left.endswith("64") else 5e-5
                        require(
                            math.isfinite(delta) and delta <= budget, "device difference budget"
                        )
                else:
                    require(a[key] == b[key], "non-scalar result pairing")
        result[left + "_vs_" + right] = differences
    require(
        reports["cpu64"]["records"][:39] == reports["cpu32"]["records"][:39],
        "HDC precision pairing",
    )
    return result


def exact_witness(report):
    import CayleyKernel as ck

    row = next(
        r
        for r in report["records"]
        if r["case"] == "cd_binding_extension"
        and r["dimension"] == 16
        and r["role_kind"] == "dense"
    )
    w = row["largest_inverse_witness"]
    r, x = ([Fraction(v) for v in w[key]] for key in ("role", "value"))

    def product(a, b):
        out = [Fraction(0) for _ in a]
        for i, v in enumerate(a):
            for j, u in enumerate(b):
                label = ck.basis(i + 1, j + 1)  # Trusted primitive, not under test.
                out[abs(label) - 1] += (1 if label > 0 else -1) * v * u
        return out

    bound = product(r, x)
    recovered = product([r[0]] + [-v for v in r[1:]], bound)
    require(bound == [Fraction(v) for v in w["bound"]], "exact bound witness")
    require(recovered == [Fraction(v) for v in w["recovered"]], "exact recovery witness")
    squared = sum((a - b) ** 2 for a, b in zip(recovered, x))
    require(squared == Fraction(1, 2), "exact application counterexample")
    return dict(
        dimension=16,
        role=[str(v) for v in r],
        value=[str(v) for v in x],
        bound=[str(v) for v in bound],
        recovered=[str(v) for v in recovered],
        squared_inverse_residual=str(squared),
        parenthesization="conjugate(role) * (role * value)",
        meaning="CD binding extension counterexample; not a paper claim or kernel test",
    )


def publish():
    raw = ROOT / "validation-output" / PAPER
    reports, manifests = {}, {}
    for tag in TAGS:
        folder = raw / (tag + "-baseline-v1")
        manifests[tag] = check_manifest(folder)
        report = load(folder / "report.json")
        require(
            [json.loads(line) for line in (folder / "measurements.jsonl").read_text().splitlines()]
            == report["records"],
            "JSON/JSONL pairing",
        )
        require(
            all(
                manifests[tag][key] == value
                for key, value in report["provenance"]["sources"].items()
            ),
            "source map pairing",
        )
        reports[tag] = report
    differences = pairing(reports)
    witness = exact_witness(reports["cpu64"])
    PACK.mkdir(parents=True, exist_ok=False)
    audit = dict(
        schema=1,
        reports=4,
        records=196,
        raw_manifests_verified=True,
        jsonl_pairing_verified=True,
        identical_measured_sources=True,
        paired_device_differences=differences,
        originals={},
        published_sources={},
    )
    keep = (
        "schema",
        "paper",
        "reviewed_pdf_sha256",
        "parameters",
        "versions",
        "rng",
        "expected_records",
        "records",
        "failures",
        "status",
        "execution",
        "provenance",
        "device",
    )
    for tag, report in reports.items():
        folder = raw / (tag + "-baseline-v1")
        origin = {
            name: sha(folder / name)
            for name in ("report.json", "measurements.jsonl", "SHA256SUMS.json")
        }
        audit["originals"][tag] = origin
        extract = {key: report[key] for key in keep if key in report}
        extract["original_file_sha256"] = origin
        (PACK / (tag + ".json")).write_text(json.dumps(extract, indent=2, allow_nan=False) + "\n")
    for name, digest in reports["cpu64"]["provenance"]["sources"].items():
        # Historical manuscript drafts remain in raw originals. Publish measured code/configuration.
        if Path(name).suffix == ".md":
            continue
        dest = PACK / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw / "cpu64-baseline-v1" / name, dest)
        audit["published_sources"][name] = digest
    (PACK / "exact-d16-witness.json").write_text(json.dumps(witness, indent=2) + "\n")
    (PACK / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    write_manifest()


def write_manifest():
    hashes = {
        p.relative_to(PACK).as_posix(): sha(p)
        for p in sorted(PACK.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS.json"
    }
    (PACK / "SHA256SUMS.json").write_text(json.dumps(hashes, indent=2) + "\n")


def verify():
    manifest = check_manifest(PACK)
    reports = {tag: load(PACK / (tag + ".json")) for tag in TAGS}
    differences = pairing(reports)
    audit = load(PACK / "audit.json")
    require(audit["paired_device_differences"] == differences, "reviewed pair measurements")
    for name, digest in audit["published_sources"].items():
        require(
            manifest[name] == digest == reports["cpu64"]["provenance"]["sources"][name],
            "published measured source identity",
        )
    require(
        load(PACK / "exact-d16-witness.json") == exact_witness(reports["cpu64"]),
        "exact certificate",
    )
    print(
        "Verified 196 reviewed records, measured sources, pairing, checksums and exact binding witness."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="create reviewed-v1 once from baseline reports"
    )
    args = parser.parse_args()
    if args.publish:
        publish()
    verify()
