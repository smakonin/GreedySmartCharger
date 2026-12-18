"""Separate, retrospective information sensitivity check. Recompute from archived daily contributions."""

from paths import TARIFFS, np, putcsv, readcsv
from boot import hhcounts


def summarize():
    primary = np.load("out/seasonal_daily.npz")
    ref = np.load("out/season_local_daily.npz")
    ids = primary["ids"].tolist()
    assert ids == ref["ids"].tolist()
    households = np.array([int(s[1:4]) for s in ids])
    m = np.array([int(s.endswith("20120301")) for s in ids])
    uniq, idx, num = np.unique(households, return_inverse=True, return_counts=True)
    n = len(uniq)
    assert n == 139 and sum(m) == 138
    rows = readcsv("out/season_local_checked.csv")
    assert len(rows) == 3312
    names = []
    data = []
    cases = []
    for t in TARIFFS:
        for a, v in (("H", "H"), ("M", "PV-M")):
            pfg = primary[t + "__PFG"]
            prior = primary[t + "__MPC-" + v]
            x = ref[t + "_" + a + "_0"]
            y = ref[t + "_" + a + "_1"]
            for k, q in [
                ("MPC-PFG", x - pfg),
                ("SCR-PFG", y - pfg),
                ("SCR-MPC", y - x),
                ("MPC-ForecastMPC", x - prior),
            ]:
                names.append(dict(tariff=t, allocation=a, contrast=k))
                data.append(q)
            for g, b in [(0, x), (1, y)]:
                match = [
                    r
                    for r in rows
                    if r["tariff"] == t
                    and r["allocation"] == a
                    and int(r["shield"]) == g
                ]
                assert ids == [z["cid"] for z in match]
                d = (b - pfg).sum(1)
                assert (
                    np.max(np.abs(d - np.array([float(q["regret"]) for q in match])))
                    < 1e-8
                )
                fallback = np.array([float(q["fallback_fraction"]) for q in match])
                rate = np.mean(np.bincount(idx, weights=fallback) / num)
                cases.append(
                    dict(
                        tariff=t,
                        allocation=a,
                        shield=g,
                        windows=len(d),
                        homes=n,
                        terminal_above_1=int((d > 1 + 1e-8).sum()),
                        max_terminal=d.max(),
                        fallback_fraction=rate,
                        mean_regret=np.mean(np.bincount(idx, weights=d) / num),
                        september=d[m == 0].mean(),
                        march=d[m == 1].mean(),
                    )
                )
    a = np.stack(data, axis=-1)
    z = np.zeros((n, 2, 30, len(names)))
    z[idx, m] = a / num[idx, None, None]
    arr = z.sum(axis=(1, 2))
    hh = hhcounts(n, 20261218)
    stats = dict(
        mean=arr.mean(axis=0),
        median=np.median(arr, axis=0),
        lower=(arr < -1e-7).sum(0),
        higher=(arr > 1e-7).sum(0),
        ties=(np.abs(arr) <= 1e-7).sum(0),
    )
    for L in (7, 3, 14):
        rng = np.random.default_rng(20261218 + L)
        start = rng.integers(0, 30, (10000, 2, (30 + L - 1) // L))
        draw = ((start[..., None] + np.arange(L)) % 30).reshape(10000, 2, -1)[:, :, :30]
        sample = np.zeros((10000, len(names)))
        for j in range(2):
            h = np.zeros((10000, 30))
            np.add.at(h, (np.arange(10000)[:, None], draw[:, j, :]), 1)
            for i in range(0, len(h), 250):
                sl = slice(i, i + 250)
                sample[sl] += np.einsum(
                    "bs,bsk->bk",
                    h[sl],
                    (hh[sl] @ z[:, j].reshape(n, -1)).reshape(250, 30, -1),
                )
        for i in (0, 51, -1):
            x = hh[i] @ (z[:, 0, draw[i, 0]].sum(1) + z[:, 1, draw[i, 1]].sum(1))
            assert abs(x - sample[i]).max() < 1.0e-8
        stats["joint" + str(L) + "_lo"], stats["joint" + str(L) + "_hi"] = np.quantile(
            sample, [0.025, 0.975], axis=0
        )
    for i, c in enumerate(names):
        c.update({k: y[i] for k, y in stats.items()})
    putcsv("tables/season_local_bootstrap.csv", names)
    putcsv("tables/season_local_losses.csv", cases)
    print("OK", len(names), len(cases))


if __name__ == "__main__":
    summarize()
