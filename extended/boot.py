"""Paired bootstrap of realized daily contributions, common circular calendar blocks within each start.
Never concatenate or replay battery states across sampled blocks. One archived trace per case/tariff/policy.
"""

from paths import TARIFFS, np, protocol, putcsv, readcsv, save, sha, utc
from collections import Counter


def percentiles(x):
    notes = ["lo", "hi", "u6", "u8", "l3", "u3"]
    q = [0.025, 0.975, 1 - 0.05 / 6, 1 - 0.05 / 8, 0.05 / 6, 1 - 0.05 / 6]
    return dict(zip(notes, np.quantile(x, q, axis=0), strict=True))


def hhcounts(n, seed):
    draws = np.random.default_rng(seed).integers(0, n, (10000, n))
    counts = np.zeros(draws.shape, float)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    assert np.all(counts.sum(axis=1) == n)
    return counts / n


def one(dataset):
    prefix = "seasonal_" if dataset == "new" else ""
    with np.load("out/" + prefix + "daily.npz") as f:
        d = {k: f[k] for k in f.files}
    ids = d.pop("ids").tolist()
    individual = [int(cid[1:4]) for cid in ids]
    homes = sorted(set(individual))
    n = len(homes)
    months = sorted({cid.split("_")[1] for cid in ids})
    assert len(months) == 2
    frequency = Counter(individual)
    spec = protocol()
    rows = []
    a = []
    assignment = [
        (homes.index(i), months.index(cid.split("_")[1]), 1 / frequency[i])
        for i, cid in zip(individual, ids)
    ]
    for t in TARIFFS:

        def getv(v):
            return d[t + "__" + v]

        names = [k.split("__")[1] for k in d if k.startswith(t + "__")]
        contrasts = (
            [(u, "PFG") for u in names if u != "PFG"]
            + [
                ("SCR-H", "MPC-H"),
                ("SCR-H", "Copy"),
                ("SCR-H", "Global"),
                ("Copy", "Global"),
            ]
            + [tuple(x) for x in spec["primary_cost_contrasts"]]
            + [("SCR-PV-M", "SCR-H")]
        )
        if "SCR-PV" in names:
            contrasts += [
                ("SCR-PV", "SCR-H"),
                ("SCR-PV-M", "SCR-PV"),
                ("SCR-PV", "MPC-PV"),
            ]

        def add(u, v, c, corr=None):
            arr = np.zeros((n, 2, 30))
            for j, (h, m, w) in enumerate(assignment):
                arr[h, m] = w * c[j]
            a.append(arr)
            rows.append(
                dict(
                    set=dataset,
                    tariff=t,
                    A=u,
                    B=v,
                    n=n,
                    windows=len(ids),
                    oct_primary=int(
                        [u, v] in spec["primary_cost_contrasts"]
                        and t != "signed"
                        and dataset == "old"
                    ),
                    metric=corr or "cost",
                )
            )

        for u, v in dict.fromkeys(contrasts):
            add(u, v, getv(u) - getv(v))
        if dataset == "old":
            tol = {
                x["cid"]: float(x["eps"])
                for x in readcsv("out/archive.csv")
                if x["tariff"] == t
                and x["variant"] == "PFG"
                and x["group"] == "primary"
            }
            for u in ("PFG", "SCR-H"):
                add(
                    u,
                    "MPC-H",
                    getv(u)
                    - getv("MPC-H")
                    - np.array([tol[c] for c in ids])[:, None] / 30,
                    "sufficiency",
                )
    data = np.stack(a, axis=-1)
    indiv = data.sum(axis=(1, 2))
    point = indiv.mean(axis=0)
    assert len(rows) == len(point)
    stats = dict(
        mean=point,
        lower=(indiv < -1e-7).sum(axis=0),
        higher=(indiv > 1e-7).sum(axis=0),
        tied=(np.abs(indiv) <= 1e-7).sum(axis=0),
        loo_min=(n * point - indiv.max(axis=0)) / (n - 1),
        loo_max=(n * point - indiv.min(axis=0)) / (n - 1),
    )

    def append(tag, x):
        stats.update({tag + "_" + k: y for k, y in percentiles(x).items()})

    for seed in (20260928, 20261001, 20261218):
        weight = hhcounts(n, seed)
        append("hh" + str(seed)[4:], weight @ indiv)
    assert np.max(np.abs(weight.sum(axis=1) - 1)) < 1e-8
    for L in (7, 3, 14):
        rng = np.random.default_rng(20261218 + L)
        draws = rng.integers(0, 30, (10000, 2, (30 + L - 1) // L))
        idx = ((draws[..., None] + np.arange(L)) % 30).reshape(10000, 2, -1)[:, :, :30]
        counts = np.zeros((10000, 2, 30))
        np.add.at(
            counts,
            (np.arange(10000)[:, None, None], np.arange(2)[None, :, None], idx),
            1,
        )
        assert (counts.sum(axis=2) == 30).all()
        timeonly = np.einsum("bmd,mdc->bc", counts, data.mean(axis=0))
        # Avoid an enormous days x contrasts x draws tensor. BLAS reduces over IDs then einsum pairs columns with identical block weights.
        out = np.zeros_like(timeonly)
        for m in range(2):
            mat = data[:, m].reshape(n, -1)
            for begin in range(0, len(out), 250):
                sl = slice(begin, begin + 250)
                out[sl] += np.einsum(
                    "bd,bdc->bc",
                    counts[sl, m],
                    (weight[sl] @ mat).reshape(250, 30, len(rows)),
                )
        for i in (0, 9999):
            manual = sum(data[:, m, idx[i, m], :].sum(axis=1) for m in range(2))
            assert max(abs(manual.mean(axis=0) - timeonly[i])) < 1e-9
            assert max(abs(weight[i] @ manual - out[i])) < 1e-9
        append("time" + str(L), timeonly)
        append("joint" + str(L), out)
    for k, r in enumerate(rows):
        for stat, y in stats.items():
            r[stat] = y[k]
    raw = [
        dict(
            customer=h,
            **{
                r["tariff"] + "__" + r["A"] + "__" + r["B"] + "__" + r["metric"]: indiv[
                    i, k
                ]
                for k, r in enumerate(rows)
            },
        )
        for i, h in enumerate(homes)
    ]
    putcsv("out/" + prefix + "paired_household.csv", raw)
    putcsv("out/" + prefix + "blocks.csv", rows)
    save(
        "out/" + prefix + "blocks.json",
        dict(
            utc=utc(),
            sha=sha(__file__),
            dataset=dataset,
            days_sha=sha("out/" + prefix + "daily.npz"),
            contrast_count=len(rows),
            seed=20261218,
            seed_days="20261218 + block length",
            coverage_days=30,
            bootstrap_replicates=10000,
            dates=months,
            n=n,
        ),
    )
    print(dataset, "paired rows", len(rows), utc())
