"""Summarise matched controllers, physical quantities and benchmark adjustments. Run after the audits."""

import pandas as pd
import numpy as np
from pathlib import Path

dest = Path("tables")
dest.mkdir(exist_ok=True)


def out(a, label):
    a.to_csv(dest / (label + ".csv"), index=False)


def df(file):
    return pd.read_csv("out/" + file + ".csv", float_precision="round_trip")


def by_home(d, by, value):
    return d.groupby(by + ["customer"])[value].mean().groupby(by).mean().reset_index()


p = ["PFG", "THB", "OMG", "MPC-H", "SCR-H"]
full = df("archive")
orig = full[full.group == "primary"].copy()
new = df("seasonal")
measures = [
    "cost",
    "objective",
    "final_soc",
    "efc",
    "discharge_ac_kwh",
    "charge_ac_kwh",
    "import_kwh",
    "curtailment_kwh",
    "loss_kwh",
    "peak_kw",
    "direct_pv_kwh",
    "fallback_time",
    "fallback_fraction",
    "max_prefix_exposure",
    "max_regret",
]


def primary():
    frames = []
    hhs = []
    samples = [("original", orig), ("additional", new)]
    for nm, d in samples:
        dates = sorted(d.start.unique())
        common = d[d.groupby("customer").start.transform("nunique") == 2]
        d = d.copy()
        d["history_base"] = 100 * d["eps"] if "eps" in d else np.nan
        for subset, f in [("all", d), ("balanced", common)]:
            for start in ["all"] + dates:
                q = f if start == "all" else f[f.start == start]
                q = q.copy()
                variables = measures + (
                    [
                        "pv_charge_kwh",
                        "grid_charge_kwh",
                        "eps",
                        "unexecuted_charge_request_kwh",
                        "unexecuted_discharge_request_kwh",
                    ]
                    if nm == "original"
                    else []
                )
                h = (
                    q.groupby(["tariff", "variant", "customer"])[variables]
                    .mean()
                    .reset_index()
                )
                h["periods"] = nm
                h["subset"] = subset
                h["start"] = start
                a = h.merge(
                    h[h.variant == "PFG"].drop(columns="variant"),
                    on=["tariff", "customer", "periods", "subset", "start"],
                    validate="many_to_one",
                    suffixes=["", "_ref"],
                )
                for v in variables:
                    a["d_" + v] = a[v] - a[v + "_ref"]
                a["saving"] = (a.d_cost < -1.0e-7).astype(int)
                a["same"] = (a.d_cost.abs() <= 1.0e-7).astype(int)
                a["save_no_extra_EFC"] = a.saving * (a.d_efc <= 0)
                a["save_no_extra_peak"] = a.saving * (a.d_peak_kw <= 0)
                a["joint"] = a.saving * (a.d_efc <= 0) * (a.d_peak_kw <= 0)
                a["joint_tol"] = a.saving * (a.d_efc <= 1e-7) * (a.d_peak_kw <= 1e-7)
                hit = (a.variant == "SCR-H") & (a.tariff == "tou")
                if subset == "all" and start == "all":
                    assert (a.loc[hit, "joint"] == a.loc[hit, "joint_tol"]).all()
                if subset == "all" and start == "all":
                    hhs.append(a)
                gr = a.groupby(["periods", "subset", "start", "tariff", "variant"])
                y = gr[variables + ["d_" + v for v in variables]].mean()
                y["n"] = gr.size()
                for k in [
                    "saving",
                    "same",
                    "save_no_extra_EFC",
                    "save_no_extra_peak",
                    "joint",
                    "joint_tol",
                ]:
                    y[k] = gr[k].sum()
                y["median_delta_cu"] = gr.d_cost.median()
                y["mean_cost_rank_5"] = (
                    y.reset_index()
                    .query("variant in @p")
                    .groupby(["periods", "subset", "start", "tariff"])
                    .cost.rank(method="min")
                    .set_axis(
                        y.reset_index()
                        .query("variant in @p")
                        .set_index(["periods", "subset", "start", "tariff", "variant"])
                        .index
                    )
                )
                frames.append(y.reset_index())
    out(pd.concat(frames), "primary_by_period")
    out(pd.concat(hhs), "paired_by_home")
    sens = full.query('group!="primary"')
    q = orig[
        orig.customer.isin(sens.customer.unique())
        & orig.variant.isin(sens.variant.unique())
    ]
    allq = pd.concat([q, sens])
    a = by_home(
        allq,
        ["tariff", "group", "variant"],
        [
            "cost",
            "objective",
            "loss_kwh",
            "final_soc",
            "efc",
            "peak_kw",
            "discharge_ac_kwh",
            "fallback_fraction",
            "direct_pv_kwh",
            "grid_charge_kwh",
            "curtailment_kwh",
        ],
    )
    out(a, "october_diagnostics")
    for nm in ["original", "seasonal"]:
        q = df(nm + "_admissions")
        out(
            q.groupby(["tariff", "scope"])[
                [
                    "count",
                    "copy",
                    "repair",
                    "repair_only",
                    "reverse",
                    "common",
                    "common_changes",
                    "strict_1e8",
                    "common_strict",
                    "extra_diff",
                    "already_out",
                    "prior_above",
                ]
            ]
            .sum()
            .reset_index(),
            nm + "_admission_counts",
        )
    q = orig[
        orig.variant.isin(
            ["PFG", "MPC-H", "MPC-PV", "MPC-PV-M", "SCR-H", "SCR-PV", "SCR-PV-M"]
        )
    ]
    base = by_home(
        q, ["tariff", "variant"], ["cost", "efc", "peak_kw", "discharge_ac_kwh"]
    )
    a = []
    for lam in (0.0, 0.005, 0.02, 0.05, 0.1):
        y = base.copy()
        y["fee"] = lam
        y["total"] = y.cost + lam * y.discharge_ac_kwh
        y["difference"] = y.total - y.tariff.map(
            y[y.variant == "PFG"].set_index("tariff").total
        )
        a.append(y)
    out(pd.concat(a), "october_fixed_wear")


def extras():
    a = df("extension")
    y = a[a.scenario == "allowance"]
    h = orig[orig.variant.isin(["SCR-H", "SCR0"])].copy()
    h["level"] = (h.variant == "SCR-H").astype(float)
    q = pd.concat([y, h])
    assert len(q) == 4035
    summary = []
    for (t, b), d in q.groupby(["tariff", "level"]):
        hh = d.groupby("customer")[
            ["regret", "fallback_fraction", "fallback_time", "efc", "peak_kw"]
        ].mean()
        summary.append(
            dict(
                tariff=t,
                allowance=b,
                homes=len(hh),
                mean_cu=hh.regret.mean(),
                median_cu=hh.regret.median(),
                lower=int((hh.regret < -1.0e-7).sum()),
                tied=int((hh.regret.abs() <= 1.0e-7).sum()),
                max_end_cu=d.regret.max(),
                max_prefix_cu=d.max_regret.max(),
                max_exposure=d.max_prefix_exposure.max(),
                mean_fallback=hh.fallback_fraction.mean(),
                mean_time=hh.fallback_time.mean(),
                events=int(d.fallback_segments.sum()),
                at_99pct=int((d.max_prefix_exposure >= 0.99 * b - 1e-8).sum())
                if b
                else None,
            )
        )
    out(pd.DataFrame(summary), "cost_limits")
    for tag in ("capacity", "signed", "market"):
        b = a[a.scenario == tag]
        if tag == "signed":
            b = pd.concat(
                [
                    b,
                    orig[
                        (orig.tariff == "signed")
                        & orig.variant.isin(p + ["SCR-PV-M", "MPC-PV-M"])
                    ].assign(level=0.0),
                ]
            )
        y = by_home(b, ["tariff", "level", "variant"], measures + ["regret"])
        y["rank"] = y.groupby(["tariff", "level"]).cost.rank(method="min")
        out(y, tag + "_rankings")
    w = pd.read_csv("summaries/wear.csv")
    w["rank"] = w.groupby(["tariff", "fee", "mode"]).objective.rank(method="min")
    out(w, "wear_rankings")


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        globals()[k]()
