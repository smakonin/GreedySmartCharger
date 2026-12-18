"""Check stored, final case metrics against fresh execution. Random controls use precomputed leave-one-household-out rates."""

import csv
import math
from pathlib import Path
from paths import TARIFFS, get, np, putcsv, readings, save
from source_check import build_cases
from daily import totals, contrasts, check_days
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse


def collect(selection, small):
    tasks = {cid: [] for cid in selection}
    families = [
        "archive",
        "seasonal",
        "extension",
        "stress",
        "first_slot_amended",
        "season_local_checked",
    ]
    for family in families + ["original_admissions", "seasonal_admissions"]:
        with open("out/" + family + ".csv", newline="") as f:
            for x in csv.DictReader(f):
                if x["cid"] not in tasks:
                    continue
                if small:
                    if family in ("archive", "seasonal"):
                        if (
                            x["tariff"] != "tou"
                            or x.get("group", "primary") != "primary"
                            or x["variant"] not in ("PFG", "MPC-H", "SCR-H")
                        ):
                            continue
                    elif family in ("first_slot_amended", "season_local_checked"):
                        if (
                            x["tariff"] != "tou"
                            or x["allocation"] != "H"
                            or x.get("current", "1") != "1"
                            or x.get("future", "weekday") != "weekday"
                        ):
                            continue
                    elif family.endswith("_admissions"):
                        if x["tariff"] != "tou":
                            continue
                    else:
                        continue
                tasks[x["cid"]].append((family, x))
    for cid, items in tasks.items():
        assert len(items) >= 8
    return tasks


def worker(task):
    cid, records, short = task
    from household_meter import tariff_bands, replay_meter
    from household_controller import HouseholdController
    from household_liability_v2 import ExecutedLiability
    from physical_simulator import BatterySpec
    from pv_priority_controller import ForecastBook, VARIANTS, replay_variant
    from pv_priority_planner import MODEL_VERSION
    from household_artifacts import pack_result, verify_result, metrics
    from pv_priority_diagnostics import annotate_execution
    from observations import admissions
    from seasonal import get_run
    from extension import execute
    from first_slot import run_cell
    from first_correction import run_oracle_future
    import stress_v3 as st

    target = Path("tmp/inputs") / cid
    rr = readings(target / "inputs.npz")
    cases = []
    checked = 0
    worst = 0.0
    origin = cid.endswith(("20120701", "20130101"))
    pr = get("stress_v3/probability.json")
    hist = {
        (x["tariff"], x["scope"]): x
        for name, x in records
        if name.endswith("_admissions")
    }
    active = None
    technical = 0
    base, extra, local, current = {}, {}, {}, {}

    def compare(x, z, context):
        nonlocal checked, worst
        count = 0
        for k, val in z.items():
            if (
                k not in x
                or not x[k]
                or val is None
                or isinstance(val, (str, dict, list))
            ):
                continue
            error = abs(float(x[k]) - float(val))
            assert math.isfinite(error) and error <= 1e-8, (
                cid,
                context,
                k,
                x[k],
                val,
                error,
            )
            worst = max(worst, error)
            checked += 1
            count += 1
        return count

    for family, x in records:
        if family.endswith("_admissions"):
            continue
        t = x["tariff"]
        v = x.get("variant", "")
        group = x.get("group", "primary")
        cap = x.get("level") if x.get("scenario") in ("capacity", "wear") else None
        group_key = family, t, group, x.get("scenario"), cap
        if active != group_key:
            active = group_key
            books = {}
            cells = None
        if t in TARIFFS:
            b = BatterySpec()
            m = ExecutedLiability(tariff_bands(30, t), b)
        if family in ("archive", "seasonal"):
            if group != "primary":
                method = (
                    "perfect" if group == "perfect_forecast_diagnostic" else "weekday"
                )
                value = {"terminal_01425": 0.1425, "terminal_0076": 0.076}.get(
                    group, 0.0
                )
                n = 251 if group == "grid_251" else 501
                m = ExecutedLiability(tariff_bands(30, t), b, value)
                key = MODEL_VERSION if v.endswith("-PV-M") else "legacy"
                if key not in books:
                    books[key] = ForecastBook(rr, m.bands, method, model_version=key)
                guard = VARIANTS[v][2]
                r = replay_variant(
                    rr, m, v, books[key], states=n, budget=1.0 if guard else 0.0
                )
                verify_result(
                    r, b, value, "repair" if guard else None, 1.0 if guard else 0.0
                )
                z = metrics(r, b, dict(terminal_value=value))
                z.update(annotate_execution(r, b))
            elif v == "SCR0":
                if "legacy" not in books:
                    books["legacy"] = ForecastBook(rr, m.bands)
                r = replay_meter(
                    rr,
                    m,
                    HouseholdController("MPC", 501, 0.0, books["legacy"]),
                    certificate="repair",
                    budget=0.0,
                )
                verify_result(r, b, 0.0, "repair", 0.0)
                z = metrics(r, b, dict(terminal_value=0.0))
            else:
                r, z = get_run(rr, m, v, books)
                if origin and v in VARIANTS:
                    z.update(annotate_execution(r, b))
                if v == "SCR-H":
                    tr = target / (t + "-trace.npz")
                    pack_result(tr, r)
                    for y in admissions(cid, t, tr, target / (t + "-admissions.npz")):
                        assert (
                            compare(
                                hist[t, y["scope"]],
                                y,
                                (family, t, "admissions", y["scope"]),
                            )
                            >= 10
                        )
                        technical += 1
            if "segments" in x:
                assert int(x["segments"]) == len(r["trace"])
            if group == "primary":
                base[t, v] = totals(r, "cost")
                if v == "PFG":
                    base[t, "greedy_discharge"] = totals(r, "discharge_ac_kwh")
            del r
        elif family == "extension":
            r, z = execute({**x, "level": float(x["level"])}, rr, x["start"], books)
            extra[t, x["scenario"], float(x["level"]), v] = tuple(
                totals(r, field)
                for field in ("cost", "shadow_cost", "discharge_ac_kwh")
            )
            del r
        elif family == "stress":
            if cells is None:
                cells = st.make_book(rr, m)
            mode = x["mode"]
            i = int(x["replicate"])
            lag = int(x["delay"])
            coin = pr[t][str(int(cid[1:4]))] if i >= 0 else 0.0
            assert coin == float(x["probability"])
            seed = st.draw_key(cid, t, i) if i >= 0 else None
            z, _ = st.replay(
                rr,
                m,
                cells,
                mode,
                delay=lag,
                coin=coin,
                seed=seed,
                audit=i <= 0,
                trace=False,
            )
        else:
            a = x["allocation"]
            present = int(x.get("current", 1))
            forecast = x.get("future", "weekday")
            protected = int(x["shield"])
            if forecast == "perfect" and not present:
                assert not protected
                z, daily, _ = run_oracle_future(rr, m, a)
            else:
                key = a, forecast
                if key not in books:
                    books[key] = ForecastBook(
                        rr,
                        m.bands,
                        forecast,
                        model_version="legacy" if a == "H" else MODEL_VERSION,
                    )
                z, daily = run_cell(rr, m, books[key], a, present, protected)
            if origin:
                local[t, a, present, forecast, protected] = daily[:, 0]
            else:
                current[x["key"]] = daily[:, 0]
        assert compare(x, z, (family, t, v, group)) >= 15, (family, t, v, group)
        result = dict(cid=cid, source=family, tariff=t, group=group, variant=v)
        for k in (
            "allocation",
            "current",
            "future",
            "shield",
            "mode",
            "replicate",
            "delay",
            "scenario",
            "level",
        ):
            result[k] = x.get(k, "")
        result.update(
            {
                key: value
                for key, value in z.items()
                if key in x and isinstance(value, (int, float, np.integer, np.floating))
            }
        )
        cases.append(result)
    assert technical == (3 if short else 9)
    expected = 5 if short else (305 if origin else 42)
    if (
        not short
        and origin
        and any(x.get("group", "primary") != "primary" for family, x in records)
    ):
        expected += 81
    assert len(cases) == expected, (cid, len(cases), expected)
    groups = {
        "daily" if origin else "seasonal_daily": {
            t + "__" + v: d for (t, v), d in base.items() if v != "greedy_discharge"
        }
    }
    if origin and not short:
        groups.update(contrasts(base, local, extra))
    if current:
        groups["season_local_daily"] = current
    nday, dayerr = check_days(cid, groups)
    return cases, dict(
        cid=cid,
        rows=len(cases),
        comparisons=checked,
        daily_values=nday,
        max_absolute_error=max(worst, dayerr),
        admission_summaries=technical,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sample", "replay"])
    p.add_argument("--ausgrid", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    short = a.mode == "sample"
    selection = (
        ["A248_20120701", "A248_20110901"]
        if short
        else (None if a.cases == ["all"] else a.cases)
    )
    import stress_v3 as stress

    assert stress.rates() == get("stress_v3/probability.json")
    inputs = build_cases(a.ausgrid, selection, Path("tmp/inputs"))
    keys = [x["cid"] for x in inputs]
    if selection is not None and len(keys) != len(selection):
        p.error("Duplicate case ID")
    grouped = collect(keys, short)
    reports = []
    counts = Counter()
    if a.output:
        a.output.mkdir(parents=True)
        putcsv(a.output / "inputs.csv", inputs)
    todo = [(cid, grouped[cid], short) for cid in keys]
    with ProcessPoolExecutor(max_workers=min(a.jobs, len(todo))) as pool:
        for solved, r in pool.map(worker, todo):
            if short:
                print(
                    r["cid"],
                    [
                        (
                            x["variant"]
                            or ("local SCR" if x["shield"] == "1" else "local MPC"),
                            round(x["cost"], 6),
                        )
                        for x in solved
                    ],
                )
            reports.append(r)
            counts.update(x["source"] for x in solved)
            if a.output:
                putcsv(a.output / (r["cid"] + ".csv"), solved)
                putcsv(a.output / "completed.csv", reports)
            print(len(reports), "of", len(keys), r, flush=True)
    if selection is None:
        assert sum(counts.values()) == 95257
    print("Compared", sum(counts.values()), "case results", dict(counts))
    print("Largest discrepancy", max(x["max_absolute_error"] for x in reports))
    if a.output:
        save(
            a.output / "verification.json",
            dict(
                windows=len(reports),
                counts=dict(counts),
                max_absolute_error=max(x["max_absolute_error"] for x in reports),
            ),
        )


if __name__ == "__main__":
    main()
