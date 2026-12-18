import sys
from paths import np, putcsv
from boot import hhcounts


def bootstrap(phase):
    with np.load("out/sensitivity_" + phase + "_daily.npz") as f:
        h = f["ids"].tolist()
        names = [n for n in f.files if n != "ids"]
        x = np.stack([f[k] for k in names], axis=-1)
    households = np.array([int(s[1:4]) for s in h])
    m = np.array([int(s.endswith("20130101")) for s in h])
    uniq, idx, num = np.unique(households, return_inverse=True, return_counts=True)
    n = len(uniq)
    assert n == 138
    arr = np.zeros((n, 2, 30, len(names)))
    arr[idx, m] = x / num[idx, None, None]
    assert np.isfinite(arr).all()
    base = arr.sum(axis=(1, 2))
    hh = hhcounts(n, 20261218)
    stats = dict(
        mean=base.mean(0),
        median=np.median(base, axis=0),
        lower=(base < -1.0e-7).sum(0),
        tied=(abs(base) <= 1.0e-7).sum(0),
        higher=(base > 1.0e-7).sum(0),
    )
    stats["hh_lo"], stats["hh_hi"] = np.quantile(hh @ base, [0.025, 0.975], axis=0)
    for L in [7, 3, 14]:
        rng = np.random.default_rng(20261218 + L)
        start = rng.integers(0, 30, (10000, 2, (30 + L - 1) // L))
        draws = ((start[..., None] + np.arange(L)) % 30).reshape(10000, 2, -1)[
            :, :, :30
        ]
        x = np.zeros((10000, len(names)))
        for j in range(2):
            ht = np.zeros((10000, 30))
            np.add.at(ht, (np.arange(10000)[:, None], draws[:, j, :]), 1)
            for k in range(0, 10000, 100):
                sl = slice(k, k + 100)
                x[sl] += np.einsum(
                    "bs,bsk->bk",
                    ht[sl],
                    (hh[sl] @ arr[:, j].reshape(n, -1)).reshape(100, 30, -1),
                )
        for z in (0, -1):
            expected = hh[z] @ (
                arr[:, 0, draws[z, 0], :].sum(1) + arr[:, 1, draws[z, 1], :].sum(1)
            )
            assert abs(expected - x[z]).max() < 1.0e-8
        stats["joint" + str(L) + "_lo"], stats["joint" + str(L) + "_hi"] = np.quantile(
            x, [0.025, 0.975], axis=0
        )
    putcsv(
        "tables/sensitivity_" + phase + "_bootstrap.csv",
        [
            dict(contrast=key, **{k: v[j] for k, v in stats.items()})
            for j, key in enumerate(names)
        ],
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        bootstrap(arg)
