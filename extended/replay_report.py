"""Additional post hoc diagnostics for the information comparison and random controls."""

import pandas as pd, numpy as np


def read(name):
    return pd.read_csv("out/" + name + ".csv", float_precision="round_trip")


def tail():
    org = (
        read("archive")
        .query(
            "group=='primary' and variant in ['MPC-H','SCR-H','MPC-PV-M','SCR-PV-M']"
        )
        .copy()
    )
    org["allocation"] = org.variant.str[-1]
    org["current"] = 0
    org["future"] = "weekday"
    org["shield"] = org.variant.str.startswith("SCR").astype(int)
    fs = read("first_slot_amended")
    fs["fallback_fraction"] = fs.fallback_segments / fs.segments_checked
    x = pd.concat([org, fs])
    assert len(x) == 269 * 3 * 12
    metrics = [
        "regret",
        "cost",
        "efc",
        "peak_kw",
        "curtailment_kwh",
        "loss_kwh",
        "import_kwh",
        "final_soc",
        "grid_charge_kwh",
        "direct_pv_kwh",
        "discharge_ac_kwh",
        "fallback_fraction",
    ]
    groups = ["tariff", "allocation", "current", "future", "shield"]
    results = []
    for k, d in x.groupby(groups):
        assert len(d) == 269 and d["cid"].nunique() == 269
        homes = d.groupby("customer")[metrics].mean()
        z = homes.mean().to_dict()
        z.update(
            dict(zip(groups, k)),
            n=269,
            households=len(homes),
            cases_above_1=int((d.regret > 1 + 1e-8).sum()),
            max_regret=d.regret.max(),
            min_regret=d.regret.min(),
            window_p95=d.regret.quantile(0.95),
            savers=int((homes.regret < -1e-7).sum()),
        )
        results.append(z)
    a = pd.DataFrame(results)
    a.to_csv("tables/first_move_risk.csv", index=False)
    sig = x[x.tariff == "signed"].copy()
    hold = sig[(sig.current == 1) & (sig.future == "weekday") & (sig.shield == 0)]
    prices = (
        hold.groupby(["allocation", "customer"])[
            [
                "paid_import",
                "paid_cost",
                "peakend_import",
                "peakend_cost",
                "base_import",
                "base_cost",
            ]
        ]
        .mean()
        .groupby("allocation")
        .mean()
    )
    prices.to_csv("tables/first_move_price_effect.csv")
    print(prices.round(4))
    y = x[(x.allocation == "H") & (x.future == "weekday")].pivot(
        index=["customer", "cid", "tariff"],
        columns=["current", "shield"],
        values="regret",
    )
    y.columns = ["local%d_scr%d" % k for k in y.columns]
    y.reset_index().to_csv("summaries/first_move.csv", index=False)


def randoms():
    org = (
        read("archive")
        .query("group=='primary' and variant=='SCR-H'")
        .set_index(["customer", "cid", "tariff"])
    )
    mc = read("stress").query("mode!='delay'").set_index(["customer", "cid", "tariff"])
    mc["vs_scr"] = mc.regret.to_numpy() - org.regret.reindex(mc.index).to_numpy()
    mc = mc.reset_index()
    a = []
    for (t, m), part in mc.groupby(["tariff", "mode"]):
        b = part.groupby(["customer", "replicate"]).vs_scr.mean().unstack()
        assert b.shape == (138, 20)
        means = b.mean(axis=1)
        idx = np.random.default_rng(20261218).integers(0, 138, (10000, 138))
        lo, hi = np.quantile(means.to_numpy()[idx].mean(1), [0.025, 0.975])
        a.append(
            dict(
                tariff=t,
                control=m,
                extra_cost=means.mean(),
                mc_min=b.mean().min(),
                mc_max=b.mean().max(),
                MC_se=b.mean().std() / np.sqrt(20),
                hh_lo=lo,
                hh_hi=hi,
            )
        )
    pd.DataFrame(a).to_csv("tables/random_control_difference.csv", index=False)


if __name__ == "__main__":
    import sys

    for command in sys.argv[1:]:
        globals()[command]()
