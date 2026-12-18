"""Correct only the cells requesting forecast-first and perfect-future. Preserve the initial lock and records."""

import math
from paths import np
from pv_priority_controller import ForecastBook
from first_slot import (
    orig,
    pv,
    replay_meter,
    replay_pv,
    request_from_action,
    verify_result,
    metrics,
    Interval,
)
import first_slot as first


class Separated(first.Local):
    def __init__(self, oracle, forecast, planner):
        super().__init__(oracle, False, None, planner)
        self.initial = forecast
        self.forecast_method = "weekday"
        assert oracle.method == "perfect" and forecast.method == "weekday"

    def decide(self, ctx, b):
        t = ctx.time
        assert all(q.ready_at <= t for q in ctx.history)
        x = self.initial.intervals(t)[0]
        future = self.book.table(t, b, 501, 0.0)
        assert x.price == self.book.intervals(t)[0].price
        a = self.planner.first_action(x, ctx.soc, b, *future)
        return request_from_action(a, 0.5, x.price), dict(
            forecast_seconds=0.0, decision_seconds=0.0, forecast=[]
        )


def run_oracle_future(rr, m, allocation):
    model = "legacy" if allocation == "H" else pv.MODEL_VERSION
    bk = ForecastBook(rr, m.bands, "perfect", model_version=model)
    fk = ForecastBook(rr, m.bands, "weekday", model_version=model)
    planner = orig if allocation == "H" else pv
    replay = replay_meter if allocation == "H" else replay_pv
    result = replay(rr, m, Separated(bk, fk, planner), certificate=None, budget=0.0)
    err = verify_result(result, m.b, 0.0, None, 0.0)
    z = metrics(result, m.b, dict(terminal_value=0.0))
    del z["timing_seconds"]
    z.update(**err)
    for label, test in [
        ("paid", lambda x: x["price"] < 0),
        ("peakend", lambda x: x["price"] > 0.1),
        ("base", lambda x: x["price"] == 0.08),
    ]:
        x = [i for i in result["intervals"] if test(i)]
        z[label + "_import"] = math.fsum(i["import_kwh"] for i in x)
        z[label + "_cost"] = math.fsum(i["cost"] for i in x)
    assert (
        abs(sum(z[a + "_cost"] for a in ["paid", "peakend", "base"]) - z["cost"]) < 1e-8
    )
    z.update(
        direct_pv_kwh=math.fsum(
            q["power"]["direct"] * (q["end"] - q["start"]) / 3600
            for q in result["trace"]
        ),
        grid_charge_kwh=math.fsum(
            q["power"]["grid_charge"] * (q["end"] - q["start"]) / 3600
            for q in result["trace"]
        ),
    )
    daily = (
        np.array(
            [
                [q[k] for k in ["cost", "import_kwh", "curtailment_kwh", "loss_kwh"]]
                for q in result["intervals"]
            ]
        )
        .reshape(30, 48, 4)
        .sum(axis=1)
    )
    same = 0
    for k, d in enumerate(result["decisions"]):
        t = k * 1800
        past = [rr[1344 + k - 336 * w] for w in (1, 2, 3, 4)]
        actual = rr[1344 + k]
        x = fk.intervals(t)[0]
        y = bk.intervals(t)[0]
        assert all(q.ready_at <= t for q in past)
        assert (
            abs(x.load - sum(q.load_kwh for q in past) / 4) < 1.0e-12
            and abs(x.pv - sum(q.pv_kwh for q in past) / 4) < 1.0e-12
        )
        assert y.load == actual.load_kwh and y.pv == actual.pv_kwh
        same += int(x.load == y.load and x.pv == y.pv)
        if k % 71 == 0 or k == 1439:
            # Build future independently of either book. Include the current slot only in the forecast first action.
            xs = tuple(
                Interval(
                    r.load_kwh,
                    r.pv_kwh,
                    next(e.low for e in m.bands if e.start <= r.start < e.end),
                    0.5,
                )
                for r in rr[1344 + k + 1 : 1344 + k + 48]
            )
            assert xs == tuple(bk.intervals(t)[1:])
            fw = planner.continuation(xs, m.b, 501, 0.0)
            a = request_from_action(
                planner.first_action(x, d["soc"], m.b, *fw), 0.5, x.price
            )
            assert abs(a.kw - d["request"]["kw"]) < 1e-8
    assert abs(daily[:, 0].sum() - z["cost"]) < 1e-8
    return z, daily, same
