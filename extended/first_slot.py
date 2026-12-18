"""Post hoc current versus future information comparison. The additional periods use only the local, weekday subset.
Fixed after the October outcomes and the new-period ranking had been seen. Report as exploratory throughout.
"""

import math
from paths import np
from household_meter import replay_meter, request_from_action
from pv_priority_meter import replay_meter as replay_pv
from household_artifacts import verify_result, metrics
from grid_model import Interval
import native_interval_planner as orig, pv_priority_planner as pv


class Local:
    states = 501
    terminal_value = 0.0
    name = "MPC"

    def __init__(self, book, current, observation, planner):
        self.book = book
        self.forecast_method = book.method
        self.observation = observation
        self.current = current
        self.planner = planner

    def decide(self, ctx, b):
        # Supervisor supplies only a continuation table (future slots 2..48).
        # Current x comes from the regular forecast OR an instantaneous local power reading.
        t = ctx.time
        assert all(q.ready_at <= t for q in ctx.history)
        x = self.book.intervals(t)[0]
        parts = self.book.table(t, b, 501, 0.0)
        if self.current:
            load, power = self.observation(t)
            x = Interval(load * 0.5, power * 0.5, x.price, 0.5)
        act = self.planner.first_action(x, ctx.soc, b, *parts)
        return request_from_action(act, 0.5, x.price), dict(
            forecast_seconds=0.0, decision_seconds=0.0, forecast=[]
        )


def run_cell(rr, m, book, allocation, local, guard):
    which = orig if allocation == "H" else pv
    replay = replay_meter if allocation == "H" else replay_pv

    def observe(t):
        r = rr[1344 + int(t // 1800)]
        assert t == r.start
        return 2 * r.load_kwh, 2 * r.pv_kwh

    ctl = Local(book, local, observe, which)
    kind = "repair" if guard else None
    res = replay(rr, m, ctl, certificate=kind, budget=1.0 if guard else 0.0)
    err = verify_result(res, m.b, 0.0, kind, 1.0 if guard else 0.0)
    z = metrics(res, m.b, dict(terminal_value=0.0))
    del z["timing_seconds"]
    z.update(**err)
    for label, test in [
        ("paid", lambda x: x["price"] < 0),
        ("peakend", lambda x: x["price"] > 0.1),
        ("base", lambda x: x["price"] == 0.08),
    ]:
        x = [i for i in res["intervals"] if test(i)]
        z[label + "_import"] = math.fsum(i["import_kwh"] for i in x)
        z[label + "_cost"] = math.fsum(i["cost"] for i in x)
    assert (
        abs(sum(z[a + "_cost"] for a in ["paid", "peakend", "base"]) - z["cost"]) < 1e-8
    )
    z.update(
        direct_pv_kwh=math.fsum(
            q["power"]["direct"] * (q["end"] - q["start"]) / 3600 for q in res["trace"]
        ),
        grid_charge_kwh=math.fsum(
            q["power"]["grid_charge"] * (q["end"] - q["start"]) / 3600
            for q in res["trace"]
        ),
    )
    daily = (
        np.array(
            [
                [q[k] for k in ["cost", "import_kwh", "curtailment_kwh", "loss_kwh"]]
                for q in res["intervals"]
            ]
        )
        .reshape(30, 48, 4)
        .sum(axis=1)
    )
    assert abs(daily[:, 0].sum() - z["cost"]) < 1e-8
    return z, daily
