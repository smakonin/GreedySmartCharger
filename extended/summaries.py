"""Compute summary data separately from rendering, retaining all cases and weights."""

from pathlib import Path
import pandas as pd

dst = Path("summaries")
dst.mkdir(exist_ok=True)
old = pd.read_csv("out/archive.csv", float_precision="round_trip").query(
    "group=='primary'"
)
new = pd.read_csv("out/seasonal.csv", float_precision="round_trip")
P = ["PFG", "THB", "OMG", "MPC-H", "SCR-H"]
months = ["2011-09-01", "2012-03-01", "2012-07-01", "2013-01-01"]
metrics = [
    "cost",
    "efc",
    "peak_kw",
    "discharge_ac_kwh",
    "import_kwh",
    "loss_kwh",
    "final_soc",
    "curtailment_kwh",
    "fallback_fraction",
    "fallback_time",
    "max_regret",
]


def write(a, name):
    a.to_csv(dst / (name + ".csv"), index=False)


def primary():
    rows = []
    blocks = []
    for label, d, prefix in [("original", old, ""), ("additional", new, "seasonal_")]:
        a = (
            d[d.variant.isin(P)]
            .groupby(["tariff", "variant", "customer"])[metrics]
            .mean()
            .reset_index()
        )
        pairs = a.merge(
            a.query("variant=='PFG'").drop(columns="variant"),
            on=["tariff", "customer"],
            suffixes=["", "_ref"],
            how="inner",
            validate="many_to_one",
        )
        for v in metrics:
            pairs["d_" + v] = pairs[v] - pairs[v + "_ref"]
        pairs["sample"] = label
        assert len(pairs) == (138 if label == "original" else 139) * 3 * 5
        rows.append(pairs)
        b = pd.read_csv("out/" + prefix + "blocks.csv")
        b = b[(b.B == "PFG") & (b.metric == "cost") & b.A.isin(P)]
        for _, z in b.iterrows():
            s = pairs[(pairs.tariff == z.tariff) & (pairs.variant == z.A)]
            assert abs(s.d_cost.mean() - z["mean"]) < 1e-9
        b["sample"] = label
        blocks.append(b)
    write(pd.concat(rows), "households")
    write(pd.concat(blocks), "cost_intervals")
    df = pd.concat([old, new])
    all4 = df.groupby("customer").start.nunique().loc[lambda z: z == 4].index
    same = df[df.customer.isin(all4) & df.variant.isin(P)]
    assert len(all4) == 130 and len(same) == 130 * 4 * 3 * 5
    med = same.groupby(["start", "tariff", "variant"]).cost.mean().unstack()
    dx = med.subtract(med.PFG, axis=0)
    write(dx.reset_index(), "balanced_130")
    a = old[old.variant.isin(["MPC-H", "SCR-H", "PFG"])].copy()
    for t, dd in a.groupby("tariff"):
        h = (
            dd[dd.variant == "MPC-H"]
            .sort_values(["regret", "cid"], ascending=[False, True])
            .iloc[0]
            .cid
        )
        print(t, h)
    obs = []
    for lab, d in [("original", old), ("additional", new)]:
        g = d[d.variant == "SCR-H"]
        for t, ss in g.groupby("tariff"):
            obs.append(
                dict(
                    sample=lab,
                    tariff=t,
                    windows=len(ss),
                    at_peak=int((ss.max_prefix_exposure >= 0.99).sum()),
                    at_end=int((ss.regret >= 0.99).sum()),
                    cheaper=int((ss.regret < -1e-7).sum()),
                    max_regret=max(ss.regret),
                    max_exposure=max(ss.max_prefix_exposure),
                )
            )
    write(pd.DataFrame(obs), "exposure")


def extras():
    x = pd.read_csv("out/extension.csv", float_precision="round_trip")
    caps = x.query("scenario=='allowance'")
    r = old[old.variant.isin(["SCR-H", "SCR0"])].copy()
    r["level"] = (r.variant == "SCR-H").astype(float)
    caps = pd.concat([caps, r])
    assert len(caps) == 269 * 3 * 5
    measures = metrics + ["regret", "max_prefix_exposure"]
    y = (
        caps.groupby(["customer", "tariff", "level"])[measures]
        .mean()
        .reset_index()
        .merge(
            old[old.variant == "PFG"]
            .groupby(["customer", "tariff"])[metrics]
            .mean()
            .reset_index(),
            on=["customer", "tariff"],
            suffixes=["", "_pfg"],
            validate="many_to_one",
        )
    )
    for col in ["cost", "efc", "peak_kw", "discharge_ac_kwh"]:
        y["d_" + col] = y[col] - y[col + "_pfg"]
    y["lower"] = (y.regret < -1e-7).astype(int)
    out = (
        y.drop(columns="customer")
        .groupby(["tariff", "level"])
        .mean(numeric_only=True)
        .reset_index()
    )
    out["savers"] = out.lower.mul(138).round().astype(int)
    write(out, "allowance")
    wear = []
    for lam in (0, 0.005, 0.02, 0.05, 0.1):
        for case in ("fixed", "optimised"):
            d = old[old.variant.isin(P)].copy()
            if lam and case == "optimised":
                d = pd.concat(
                    [
                        d[~d.variant.isin(["MPC-H", "SCR-H"])],
                        x[(x.scenario == "wear") & (x.level == lam)],
                    ]
                )
            assert len(d) == 269 * 3 * 5
            y = (
                d.groupby(["customer", "tariff", "variant"])[
                    ["cost", "discharge_ac_kwh", "peak_kw", "efc"]
                ]
                .mean()
                .groupby(["tariff", "variant"])
                .mean()
                .reset_index()
            )
            y["objective"] = y.cost + lam * y.discharge_ac_kwh
            for t, j in y.groupby("tariff"):
                y.loc[j.index, "d_objective"] = (
                    j.objective - j[j.variant == "PFG"].objective.iloc[0]
                )
            y["fee"] = lam
            y["mode"] = case
            wear.append(y)
    write(pd.concat(wear), "wear")
    for sc in ["capacity", "market", "signed"]:
        d = x[x.scenario == sc]
        y = (
            d.groupby(["customer", "tariff", "variant", "level"])[metrics + ["regret"]]
            .mean()
            .groupby(["tariff", "variant", "level"])
            .mean()
            .reset_index()
        )
        write(y, sc)


def stress():
    df = pd.read_csv("out/stress.csv", float_precision="round_trip")
    d = df.query("mode=='delay'")
    assert len(d) == 807 * 5
    z = (
        d.groupby(["tariff", "delay"])
        .agg(
            n=("cid", "size"),
            max_excess=("excess", "max"),
            max_terminal=("terminal_excess", "max"),
            above=("any_breach", "sum"),
            end_above=("end_breach", "sum"),
        )
        .reset_index()
    )
    write(z, "delay")
    q = df[df["mode"] != "delay"]
    a = (
        q.groupby(["tariff", "mode", "customer", "replicate"])[
            [
                "cost",
                "regret",
                "fallback_fraction",
                "any_breach",
                "end_breach",
                "max_regret",
            ]
        ]
        .mean()
        .groupby(["tariff", "mode", "replicate"])
        .mean()
        .reset_index()
    )
    assert len(a) == 120
    write(a, "random_replicates")
    r = (
        a.groupby(["tariff", "mode"])
        .agg(
            cost=("cost", "mean"),
            regret=("regret", "mean"),
            low=("regret", "min"),
            high=("regret", "max"),
            fallback=("fallback_fraction", "mean"),
            breached=("any_breach", "mean"),
            ended=("end_breach", "mean"),
        )
        .reset_index()
    )
    c = (
        q.groupby(["tariff", "mode"])
        .agg(
            n=("cid", "size"),
            above=("any_breach", "sum"),
            end_above=("end_breach", "sum"),
        )
        .reset_index()
    )
    write(r.merge(c, on=["tariff", "mode"]), "random")


def firstslot():
    z = pd.read_csv("out/first_slot_amended.csv", float_precision="round_trip")
    y = old[old.variant.isin(["MPC-H", "MPC-PV-M", "SCR-H", "SCR-PV-M"])].copy()
    y["current"] = 0
    y["future"] = "weekday"
    y["shield"] = y.variant.str.startswith("SCR").astype(int)
    y["allocation"] = y.variant.map(lambda s: s[-1])
    d = pd.concat([z, y])
    assert len(d) == 269 * 3 * 12
    a = (
        d.groupby(["customer", "tariff", "allocation", "current", "future", "shield"])[
            metrics + ["regret", "grid_charge_kwh"]
        ]
        .mean()
        .groupby(["tariff", "allocation", "current", "future", "shield"])
        .mean()
        .reset_index()
    )
    write(a, "attribution")


if __name__ == "__main__":
    import sys

    for label in sys.argv[1:]:
        globals()[label]()
