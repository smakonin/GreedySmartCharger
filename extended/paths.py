import os, sys, json, csv, hashlib
from pathlib import Path
from datetime import datetime, timezone

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC / "src"))
import numpy as np


def utc():
    return datetime.now(timezone.utc).isoformat()


def get(f):
    return json.loads(Path(f).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, data, mode="w"):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open(mode) as f:
        json.dump(data, f, indent=2, allow_nan=False, default=lambda x: x.item())
        f.write("\n")


def putcsv(p, rows):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    names = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def readcsv(p):
    with Path(p).open(newline="") as stream:
        return list(csv.DictReader(stream))


def arraydict(p, *names):
    with np.load(p) as f:
        layout = json.loads(str(f["layout"]))
        return [
            {key: col for key, col in zip(layout[name]["numeric"], f[name].T)}
            for name in names
        ]


def readings(p):
    from household_meter import MeterReading

    with np.load(p) as f:
        return [
            MeterReading(
                (k - 1344) * 1800,
                (k - 1343) * 1800,
                float(l),
                float(pv),
                (k - 1343) * 1800,
            )
            for k, (l, pv) in enumerate(zip(f["load"], f["pv"], strict=True))
        ]


def protocol():
    return get("design/pv.json")


TARIFFS = ["flat", "tou", "signed"]
