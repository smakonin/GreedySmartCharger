"""Exploratory cross-check of the three simultaneous household conditions in the local-power variants."""

import pandas as pd

tables = []
homes = []


def read(name):
    return pd.read_csv("out/" + name + ".csv", float_precision="round_trip")


for orig in (True, False):
    source = "original" if orig else "additional"
    d = read("first_slot_amended" if orig else "season_local_checked")
    if orig:
        d = d.query("current==1 and future=='weekday'")
    b = read("archive" if orig else "seasonal")
    if orig:
        b = b.query("group=='primary'")
    b = b.query("variant=='PFG'")[
        ["customer", "cid", "tariff", "cost", "peak_kw", "efc"]
    ]
    z = d.merge(
        b,
        on=["customer", "cid", "tariff"],
        how="inner",
        validate="many_to_one",
        suffixes=("", "_pfg"),
    )
    assert len(z) == len(d) == (269 if orig else 276) * 12
    assert abs(z.cost_pfg - z.shadow_cost).max() < 1.0e-9
    for k in ("cost", "efc", "peak_kw"):
        z["d_" + k] = z[k] - z[k + "_pfg"]
    h = (
        z.groupby(["tariff", "allocation", "shield", "customer"])[
            ["d_cost", "d_efc", "d_peak_kw"]
        ]
        .mean()
        .reset_index()
    )
    h["periods"] = source
    homes.append(h)
    for (t, a, g), j in h.groupby(["tariff", "allocation", "shield"]):
        sav = j[j.d_cost < -1.0e-7]
        joint = sav[(sav.d_efc <= 0) & (sav.d_peak_kw <= 0)]
        joint_tol = sav[(sav.d_efc <= 1.0e-7) & (sav.d_peak_kw <= 1.0e-7)]
        out = dict(
            periods=source,
            tariff=t,
            allocation=a,
            shield=g,
            n=len(j),
            saving=len(sav),
            save_no_extra_EFC=sum(sav.d_efc <= 0),
            save_no_extra_peak=sum(sav.d_peak_kw <= 0),
            joint=len(joint),
            joint_tol=len(joint_tol),
            **j[["d_cost", "d_efc", "d_peak_kw"]].mean().to_dict(),
        )
        tables.append(out)
        if t == "tou" and a == "H" and g:
            print(out)
            print(joint.to_string(index=False))
            assert len(joint) == len(joint_tol)
pd.DataFrame(tables).to_csv("tables/local_tradeoff_totals.csv", index=False)
pd.concat(homes).to_csv("tables/local_tradeoff_households.csv", index=False)
