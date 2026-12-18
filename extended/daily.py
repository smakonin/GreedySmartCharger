"""Independently rebuild the daily vectors used in the sensitivity bootstraps."""

import numpy as np


def totals(result, field):
    entries = [x[field] for x in result["intervals"]]
    return np.asarray(entries).reshape(30, 48).sum(1)


def contrasts(base, local, extras):
    """Use the same greedy trajectory for each capacity, tariff and fee comparison."""
    sensitivity, information = {}, {}
    for (tariff, scenario, level, variant), (cost, shadow, discharge) in extras.items():
        if variant == "PFG":
            if scenario == "market":
                sensitivity[f"{tariff}__PFG__absolute"] = cost
            continue
        difference = cost - shadow
        if scenario == "wear":
            difference += level * (discharge - base[tariff, "greedy_discharge"])
            label = f"{variant}-fee{level}"
        elif scenario == "allowance":
            label = f"cap{level}"
        elif scenario == "capacity":
            label = f"{variant}-2.5kW-{level}"
        else:
            assert scenario in ("signed", "market")
            label = variant
        sensitivity[f"{tariff}__{label}__PFG"] = difference
    for t in ("flat", "tou", "signed"):
        sensitivity[f"{t}__cap0.25__cap1"] = sensitivity[f"{t}__cap0.25__PFG"] - (
            base[t, "SCR-H"] - base[t, "PFG"]
        )
        for allocation, planner in (("H", "MPC-H"), ("M", "MPC-PV-M")):
            values = {
                "forecast": base[t, planner],
                "PFG": base[t, "PFG"],
                "local": local[t, allocation, 1, "weekday", 0],
                "local_SCR": local[t, allocation, 1, "weekday", 1],
                "perfect_future": local[t, allocation, 0, "perfect", 0],
                "perfect_both": local[t, allocation, 1, "perfect", 0],
            }
            for a, b in (
                ("local", "forecast"),
                ("perfect_future", "forecast"),
                ("perfect_both", "local"),
                ("local_SCR", "local"),
                ("perfect_both", "PFG"),
                ("local", "PFG"),
                ("local_SCR", "PFG"),
            ):
                information[f"{t}__{allocation}-{a}__{b}"] = values[a] - values[b]
    sensitivity["signed__signed-local__signed-held"] = (
        sensitivity["signed__signed-local__PFG"]
        - sensitivity["signed__signed-held__PFG"]
    )
    assert len(sensitivity) == 102 and len(information) == 42
    return {
        "sensitivity_extras_daily": sensitivity,
        "sensitivity_corrected_daily": information,
    }


def check_days(cid, groups):
    """Check every reported day against the matching household and start date."""
    count = 0
    worst = 0.0
    for name, arrays in groups.items():
        with np.load("out/" + name + ".npz", allow_pickle=False) as archive:
            index = archive["ids"].tolist().index(cid)
            for key, values in arrays.items():
                reference = archive[key][index]
                assert reference.shape == values.shape == (30,)
                err = float(np.max(np.abs(reference - values)))
                assert err < 1e-8, (cid, name, key, err)
                count += 30
                worst = max(worst, err)
    return count, worst
