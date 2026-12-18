"""Offline reconstruction of the 58-day inputs in a temporary working copy. Uses only frozen windows."""

import csv
import hashlib
from datetime import datetime
from pathlib import Path
from paths import SRC, get, np, putcsv, readcsv, sha
from datetime import timedelta
from screen_ausgrid import check_row, parse_date, non24_days, interval_utc
from collections import Counter
import zipfile, io


def build_cases(archive, selected, destination):
    plan = get("design/protocol.json")
    meta = get(SRC / "data/metadata/source_adjudication.json")
    assert meta["decision"] == "accept qualified retrospective preservation copy"
    assert (
        sha(archive)
        == meta["source_archive_sha256"]
        == plan["source"]["archive_sha256"]
    )
    assert sha(SRC / "data/metadata/external_cohort.json") == meta["cohort_sha256"]
    old = get("design/inputs.json")
    ext = {c["cid"]: c["input_sha"] for c in readcsv("season/eligible.csv")}
    allcases = {**old, **ext}
    assert len(old) == 269 and len(ext) == 276 and len(allcases) == 545
    assert set(old) == {
        "A%03d_%s" % (c["customer"], c["test_start"].replace("-", ""))
        for c in get(SRC / "data/metadata/external_cohort.json")["cases"]
    }
    assert set(ext) == {
        r["cid"] for r in readcsv("season/screen.csv") if r["eligible"] == "1"
    }
    hashes = get("design/values.json")
    assert set(hashes) == set(allcases)
    allkeys = selected is None
    if selected is None:
        selected = set(allcases)
    selected = set(selected)
    if not selected or not selected <= set(allcases):
        raise ValueError(
            "Unknown case or empty selection " + str(selected - set(allcases))
        )
    periods = sorted(set(cid[5:] for cid in selected))
    windows = {
        m: [
            datetime.strptime(m, "%Y%m%d").date() + timedelta(days=i)
            for i in range(-28, 30)
        ]
        for m in periods
    }
    for month, days in windows.items():
        assert not non24_days(days)
        bounds = [interval_utc(day, i) for day in days for i in range(48)]
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    dates = set(d for days in windows.values() for d in days)
    homes = set(int(cid[1:4]) for cid in selected)
    records = {}
    seen = Counter()
    cached = {}
    with zipfile.ZipFile(archive) as z:
        for member, digest in meta["member_sha256"].items():
            raw = z.read(member)
            assert hashlib.sha256(raw).hexdigest() == digest
            reader = csv.reader(
                io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="")
            )
            for _ in range(5):
                header = next(reader)
                if header and header[0].strip() == "Customer":
                    break
            else:
                raise ValueError("Header missing")
            index = {name.strip().lower(): j for j, name in enumerate(header)}
            slots = [
                index[f"{(k * 30 % 1440) // 60}:{(k * 30) % 60:02d}"]
                for k in range(1, 49)
            ]
            for row in reader:
                if not row or not any(row):
                    continue
                assert len(row) == len(header)
                customer = int(row[index["customer"]])
                if not allkeys and customer not in homes:
                    continue
                day = row[index["date"]]
                if day not in cached:
                    cached[day] = parse_date(day)
                day = cached[day]
                if day not in dates:
                    continue
                channel = row[index["consumption category"]].strip()
                assert channel in ("GC", "GG", "CL") and 1 <= customer <= 300
                key = customer, day, channel
                seen[key] += 1
                seq = [row[i] for i in slots]
                if check_row(seq, row[index["row quality"]])["reasons"]:
                    continue
                records[key] = np.array(seq, dtype=np.float64)
    if allkeys:
        for m, days in windows.items():
            eligible = {
                "A%03d_%s" % (i, m)
                for i in range(1, 301)
                if all(
                    (i, d, c) in records and seen[i, d, c] == 1
                    for d in days
                    for c in ("GC", "CL", "GG")
                )
            }
            assert eligible == {k for k in selected if k[5:] == m}
            print(m, len(eligible), "eligible out of 300")
    report = []
    for cid in sorted(selected):
        i = int(cid[1:4])
        days = windows[cid[5:]]
        assert all(
            (i, d, c) in records and seen[i, d, c] == 1
            for d in days
            for c in ("GC", "CL", "GG")
        )
        vec = {
            c: np.concatenate([records[i, d, c] for d in days])
            for c in ["GC", "CL", "GG"]
        }
        y = vec["GC"] + vec["CL"]
        p = vec["GG"]
        assert len(y) == len(p) == 2784
        f = destination / cid / "inputs.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, load=y, pv=p)
        # Validate the actual inputs separately from ZIP/deflate container bytes.
        with np.load(f, allow_pickle=False) as arrays:
            assert set(arrays.files) == {"load", "pv"}
            digest = hashlib.sha256()
            for name in ("load", "pv"):
                values = arrays[name]
                assert (
                    values.shape == (2784,)
                    and values.dtype.kind == "f"
                    and values.dtype.itemsize == 8
                )
                digest.update(values.astype("<f8", copy=False).tobytes())
        assert digest.hexdigest() == hashes[cid], ("input value mismatch", cid)
        container = sha(f)
        report.append(
            dict(
                cid=cid,
                half_hours=len(y),
                sha256=container,
                values_sha256=digest.hexdigest(),
                npz_identical=container == allcases[cid],
            )
        )
    print(
        "Verified input values for",
        len(report),
        "windows. Identical compressed files:",
        sum(x["npz_identical"] for x in report),
    )
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    cases = ["A003_20120701"] if a.fixture else None
    result = build_cases(
        a.source, cases, SRC / "reference/cases" if a.fixture else Path("tmp/inputs")
    )
    if a.output:
        a.output.mkdir(parents=True)
        putcsv(a.output / "input-checks.csv", result)
