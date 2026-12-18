import math
from paths import TARIFFS
from seasonal import get_run
from household_meter import replay_meter, tariff_bands
from household_controller import HouseholdController
from household_liability_v2 import ExecutedLiability
from household_artifacts import metrics, verify_result
from physical_simulator import BatterySpec
from pv_priority_controller import ForecastBook
from executed_liability import PriceBand
from planners import NewController
from datetime import date


def market(d, tariff):
    bands = []
    weekday = date.fromisoformat(d).weekday()
    for i in range(1440):
        hour = i % 48 / 2
        day = (weekday + i // 48) % 7
        night = hour >= 23 or hour < 7
        peak = 16 <= hour < 21
        if tariff == "BC":
            p = 0.0763 if night else 0.1763 if peak else 0.1263
        elif tariff == "ON":
            p = 0.028 if night else 0.076 if day >= 5 else 0.284 if peak else 0.122
        else:
            raise ValueError
        t = i * 1800
        l = t
        if bands and bands[-1].low == p:
            l = bands.pop().start
        bands.append(PriceBand(l, t + 1800, p, p))
    return tuple(bands)


def make_cases(cid):
    specs = []
    for t in TARIFFS:
        for beta in [0.25, 0.50, 0.75]:
            specs.append((t, "allowance", beta, "SCR-H"))
        for cap in [5.0, 10.0, 15.0, 30.0]:
            for v in ["PFG", "THB", "OMG", "MPC-H", "SCR-H"]:
                specs.append((t, "capacity", cap, v))
        for fee in [0.005, 0.02, 0.05, 0.10]:
            for v in ["MPC-H", "SCR-H"]:
                specs.append((t, "wear", fee, v))
    for v in ["signed-held", "signed-local", "signed-greedy"]:
        specs.append(("signed", "signed", 0.0, v))
    for t in ["BC", "ON"]:
        for v in ["PFG", "THB", "OMG", "MPC-H", "SCR-H", "MPC-PV-M", "SCR-PV-M"]:
            specs.append((t, "market", 0.0, v))
    return [
        dict(cid=cid, tariff=t, scenario=sc, level=a, variant=v)
        for t, sc, a, v in specs
    ]


def special(rr, m, controller, cert, budget):
    r = replay_meter(rr, m, controller, certificate=cert, budget=budget)
    audit = verify_result(r, m.b, 0.0, cert, budget)
    z = metrics(r, m.b, dict(terminal_value=0.0))
    del z["timing_seconds"]
    z.update(
        **audit,
        max_regret=max(0.0, max(x["regret"] for x in r["trace"])),
        fallback_time=math.fsum(
            t["end"] - t["start"] for t in r["trace"] if t["fallback"]
        )
        / 2592000,
        fallback_fraction=z["fallback_segments"] / len(r["trace"]),
        direct_pv_kwh=math.fsum(
            (t["end"] - t["start"]) * t["power"]["direct"] / 3600 for t in r["trace"]
        ),
    )
    return r, z


def execute(item, rr, d, books):
    t = item["tariff"]
    v = item["variant"]
    sc = item["scenario"]
    level = item["level"]
    bands = market(d, t) if sc == "market" else tariff_bands(30, t)
    b = BatterySpec(level, 2.5, 2.5) if sc == "capacity" else BatterySpec()
    m = ExecutedLiability(bands, b)
    if sc in ["capacity", "market"]:
        return get_run(rr, m, v, books)
    if "legacy" not in books:
        books["legacy"] = ForecastBook(rr, bands)
    book = books["legacy"]
    if sc == "allowance":
        return special(
            rr, m, HouseholdController("MPC", 501, 0.0, book), "repair", level
        )
    if sc == "wear":
        return special(
            rr,
            m,
            NewController(book, "wear", fee=level),
            "repair" if v == "SCR-H" else None,
            1.0 if v == "SCR-H" else 0.0,
        )
    if sc == "signed":

        def observation(t):
            sample = rr[1344 + int(t // 1800)]
            assert t == sample.start
            return 2.0 * sample.load_kwh, 2.0 * sample.pv_kwh

        return special(rr, m, NewController(book, v, current=observation), None, 0.0)
    raise ValueError
