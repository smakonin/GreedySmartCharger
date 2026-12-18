#!/usr/bin/env python3
"""Check the extended results, rebuild paired analyses, or replay measured windows."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from shutil import copyfile, copyfileobj, which
import subprocess
import sys
import tempfile
from collections import defaultdict
from statistics import fmean

root = Path(__file__).resolve().parent
repo = root.parent
if not __debug__ or sys.version_info < (3, 11):
    raise SystemExit(
        "Use Python 3.11 or newer without -O. The scientific checks use assertions."
    )


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads((root / path).read_text(encoding="utf-8"))


def rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(root / path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def validate():
    manifest = read("../provenance/release-files.json")
    assert manifest["version"] == "v1.1.0"
    files = []
    for name, digest in manifest["files"].items():
        assert (repo / name).resolve().is_relative_to(repo) and sha(
            repo / name
        ) == digest, name
        if name.startswith("extended/"):
            files.append(name.removeprefix("extended/"))
    print("Verified", len(manifest["files"]), "release hashes.")
    original = set(read("design/inputs.json"))
    added = {r["cid"] for r in rows("season/eligible.csv")}
    assert len(original) == 269 and len(added) == 276 and not original & added
    assert added == {
        r["cid"] for r in rows("season/screen.csv") if r["eligible"] == "1"
    }
    assert original | added == set(read("design/values.json"))
    for prefix, cases in (("original", original), ("seasonal", added)):
        keys = {
            (cid, t, scope)
            for cid in cases
            for t in ("flat", "tou", "signed")
            for scope in ("initial", "event", "diagnostic")
        }
        for r in rows("out/" + prefix + "_admissions.csv.gz"):
            keys.remove((r["cid"], r["tariff"], r["scope"]))
            assert int(r["repair"]) - int(r["copy"]) == int(r["repair_only"]) - int(
                r["reverse"]
            )
            if r["scope"] == "initial":
                assert int(r["count"]) == 1440
        assert not keys
    counts = {
        "archive": 11304,
        "seasonal": 8280,
        "extension": 29590,
        "stress": 36315,
        "first_slot_amended": 6456,
        "season_local_checked": 3312,
    }
    for family, n in counts.items():
        pool = added if family in ("seasonal", "season_local_checked") else original
        if family == "archive":
            fields = ["cid", "group", "tariff", "variant"]
            expected = {
                (r["case_id"], r["group"], r["tariff"], r["variant"])
                for r in rows("design/pv.csv.gz")
            }
            assert len(expected) == 7269
            expected.update(
                (cid, "primary", t, v)
                for cid in original
                for t in ["flat", "tou", "signed"]
                for v in ["THB", "OMG", "SCR0", "Global", "Copy"]
            )
        else:
            path = "design/" + family + ".csv.gz"
            fields = list(next(rows(path)))
            expected = {tuple(r[k] for k in fields) for r in rows(path)}
        assert len(expected) == n and {x[0] for x in expected} == pool, family
        costs = {}
        for r in rows("out/" + family + ".csv.gz"):
            key = tuple(r[k] for k in fields)
            assert key in expected, (family, key)
            expected.remove(key)
            cost = float(r["cost"])
            assert (
                math.isfinite(cost)
                and abs(cost - float(r["shadow_cost"]) - float(r["regret"])) < 1e-8
            ), (family, key)
            if (
                family in ("archive", "seasonal")
                and r.get("group", "primary") == "primary"
            ):
                costs[r["cid"], r["tariff"], r["variant"]] = cost
        assert not expected, family
        if costs:
            paired(family, pool, costs)
    assert sum(counts.values()) == 95257
    print("Verified 95,257 result rows in six matrices.")
    return files


def paired(family, pool, costs):
    """Independent check of every mean import-cost contrast using equal household weights."""
    prefix = "" if family == "archive" else "seasonal_"
    for r in rows("out/" + prefix + "blocks.csv"):
        if r["metric"] != "cost":
            continue
        hh = defaultdict(list)
        t, a, b = r["tariff"], r["A"], r["B"]
        for cid in pool:
            hh[cid[:4]].append(costs[cid, t, a] - costs[cid, t, b])
        mean = fmean(fmean(x) for x in hh.values())
        assert len(hh) == int(r["n"]) and len(pool) == int(r["windows"])
        assert abs(mean - float(r["mean"])) < 1e-10, (family, t, a, b)
        if a == "SCR-H" and b == "PFG":
            print(
                f"{family:9} {t:6} SCR-H minus PFG {mean:+.3f} CU, stored joint 95% interval [{float(r['joint7_lo']):+.3f}, {float(r['joint7_hi']):+.3f}]"
            )


def scratch(d, files):
    for name in files:
        source = root / name
        if (
            name.startswith(("tables/", "summaries/"))
            or name.endswith(".csv")
            and name.startswith("out/")
        ):
            continue
        if name.startswith("design/") and name.endswith(".gz"):
            continue
        dest = d / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if name.endswith(".gz"):
            with (
                gzip.open(source, "rb") as src,
                dest.with_suffix("").open("wb") as target,
            ):
                copyfileobj(src, target)
        else:
            copyfile(source, dest)
    for name in read("../provenance/release-files.json")["files"]:
        if (
            name.startswith(
                ("src/", "tests/", "experiments/household-v3/", "data/metadata/")
            )
            or name == "pv_priority.py"
        ):
            dest = d.parent / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            copyfile(repo / name, dest)
    for n in ("tmp", "tables", "summaries"):
        (d / n).mkdir(exist_ok=True)
    return dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        GSC_BACKEND="native",
        GSC_PV_BACKEND="native",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )


def match(a, b):
    def equal(x, y):
        if x == y:
            return True
        try:
            return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10)
        except ValueError:
            return False

    if sha(a) == sha(b):
        return "exact"
    if a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n"):
        return "newline"
    with a.open(newline="") as left, b.open(newline="") as right:
        for i, (x, y) in enumerate(
            zip(csv.reader(left), csv.reader(right), strict=True), 1
        ):
            assert len(x) == len(y) and all(equal(j, k) for j, k in zip(x, y)), (
                a.name,
                i,
            )
    return "numeric"


def build(d, env):
    compiler = which(env.get("CC", "cc"))
    if not compiler:
        raise SystemExit("Install a C compiler to replay controllers.")
    dest = d.parent
    (dest / ".build").mkdir(exist_ok=True)
    apple = sys.platform == "darwin"
    flags = ["-O3", "-fno-fast-math", "-ffp-contract=off"] + (
        ["-dynamiclib"] if apple else ["-shared", "-fPIC"]
    )
    for src, lib in (
        ("continuation", "libcontinuation"),
        ("pv_priority_continuation", "libpv_priority"),
    ):
        target = dest / ".build" / (lib + (".dylib" if apple else ".so"))
        subprocess.run(
            [compiler, *flags, str(dest / "src" / (src + ".c")), "-o", str(target)],
            cwd=d,
            env=env,
            check=True,
        )
    subprocess.run(
        [compiler, *flags, "wear.c", "signed.c", "-o", "native.so"],
        cwd=d,
        env=env,
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["verify", "tables", "tests", "screen", "sample", "replay"],
        nargs="?",
        default="verify",
    )
    p.add_argument(
        "--table-python",
        default=sys.executable,
        help="Python with pandas and NumPy if separate from the numeric interpreter",
    )
    p.add_argument("--ausgrid", type=Path, help="Path to the original ZIP, read only")
    p.add_argument("--cases", nargs="+", help="One or more case identifiers, or all")
    p.add_argument(
        "--jobs", type=int, default=1, help="Number of concurrent household windows"
    )
    p.add_argument(
        "--output",
        type=Path,
        help="New destination for regenerated CSVs, or replay reports",
    )
    a = p.parse_args()
    if a.mode == "tests" and a.output:
        p.error("tests prints its findings to the terminal")
    if a.mode in ("sample", "replay", "screen", "tests") and not a.ausgrid:
        p.error("Supply --ausgrid with the original, unmodified archive.")
    if a.mode == "replay" and not a.cases:
        p.error("Specify --cases with one or more IDs or all.")
    if a.jobs < 1:
        p.error("--jobs must be positive")
    if a.output and a.output.exists():
        p.error("Choose a new output directory.")
    if a.cases and a.mode != "replay":
        p.error("Case selection is for replay mode.")
    if a.output and a.mode == "verify":
        p.error("verify prints its findings to the terminal")
    files = validate()
    if a.mode == "verify":
        return
    with tempfile.TemporaryDirectory(prefix="gsc-") as tmp:
        d = Path(tmp) / "extended"
        d.mkdir()
        env = scratch(d, files)

        def run(*cmd, python=sys.executable):
            subprocess.run([python, "-B", "-u", *cmd], env=env, cwd=d, check=True)

        if a.mode in ("tables",):
            run("-c", "import boot; boot.one('old'); boot.one('new')")
            run("extra_blocks.py", "extras", "corrected")
            run("local_summary.py")
            run(
                "summaries.py",
                "primary",
                "extras",
                "stress",
                "firstslot",
                python=a.table_python,
            )
            run("analysis_tables.py", "primary", "extras", python=a.table_python)
            run("replay_report.py", "tail", "randoms", python=a.table_python)
            run("local_tradeoffs.py", python=a.table_python)
            files_out = [
                n
                for n in files
                if n.startswith(("tables/", "summaries/")) and n.endswith(".csv")
            ]
            files_out += [
                "out/" + k + p + ".csv"
                for k in ("", "seasonal_")
                for p in ("blocks", "paired_household")
            ]
            assert len(files_out) == 38
            checks = [match(root / f, d / f) for f in files_out]
            print(
                "Derived tables verified",
                len(checks),
                "byte-identical",
                checks.count("exact"),
                "line endings only",
                checks.count("newline"),
                "numerically equivalent",
                checks.count("numeric"),
            )
            if a.output:
                a.output.mkdir(parents=True)
                for f in files_out:
                    (a.output / f).parent.mkdir(parents=True, exist_ok=True)
                    copyfile(d / f, a.output / f)

        elif a.mode == "screen":
            args = ["source_check.py", str(a.ausgrid.resolve())]
            if a.output:
                args += ["--output", str(a.output.resolve())]
            run(*args)
        elif a.mode == "tests":
            build(d, env)
            run("source_check.py", str(a.ausgrid.resolve()), "--fixture")
            engine = d.parent
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                cwd=engine,
                check=True,
                env=dict(env, PYTHONPATH=str(engine / "src")),
            )
            run("planners.py")
            result = json.loads((d / "design/planner_preflight.json").read_text())
            for field in ["zero_fee_exact", "fee_exhaustive", "signed_LP"]:
                assert result[field] == read("design/planner_preflight.json")[field]
        else:
            build(d, env)
            args = [
                a.mode,
                "--ausgrid",
                str(a.ausgrid.resolve()),
                "--jobs",
                str(a.jobs),
            ]
            if a.cases:
                args += ["--cases", *a.cases]
            if a.output:
                args += ["--output", str(a.output.resolve())]
            run("replay.py", *args)
    print("Completed", a.mode)


if __name__ == "__main__":
    main()
