import math
import paths  # noqa: F401  Ensure the engine is on the import path.
from household_meter import replay_meter
from household_artifacts import verify_result, metrics
from household_controller import HouseholdController
from pv_priority_controller import ForecastBook, VARIANTS, replay_variant
from pv_priority_planner import MODEL_VERSION


def get_run(rr, m, v, books):
    planner = MODEL_VERSION if v.endswith("-PV-M") else "legacy"
    if planner not in books:
        books[planner] = ForecastBook(rr, m.bands, "weekday", model_version=planner)
    book = books[planner]
    cert = {"Copy": "copy", "Global": "global"}.get(
        v, "repair" if v.startswith("SCR") else None
    )
    budget = 1.0 if cert else 0.0
    if v in VARIANTS:
        r = replay_variant(rr, m, v, book, states=501, budget=budget)
    else:
        r = replay_meter(
            rr,
            m,
            HouseholdController("MPC" if cert else v, 501, 0.0, book),
            certificate=cert,
            budget=budget,
        )
    audit = verify_result(r, m.b, 0.0, cert, budget)
    z = metrics(r, m.b, dict(terminal_value=0.0))
    del z["timing_seconds"]
    z.update(
        **audit,
        max_regret=max(0.0, max(t["regret"] for t in r["trace"])),
        fallback_time=math.fsum(
            t["end"] - t["start"] for t in r["trace"] if t["fallback"]
        )
        / 2592000,
        fallback_fraction=z["fallback_segments"] / len(r["trace"]),
        direct_pv_kwh=math.fsum(
            (t["end"] - t["start"]) * t["power"]["direct"] / 3600 for t in r["trace"]
        ),
    )
    assert len(r["decisions"]) == 1440 and audit["independent_max_residual"] < 1e-7
    if cert:
        assert (
            z["max_prefix_exposure"] <= budget + 1e-8
            and z["max_regret"] <= budget + 1e-8
        )
    return r, z
