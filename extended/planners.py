"""Independent opportunity-value controller and stage-wise linear discharge penalty."""

import time
from paths import HERE, np, save, utc
import ctypes as ct
from grid_dp import action_for_transition
from grid_model import Interval, transition
from physical_simulator import BatterySpec
from household_meter import BatteryRequest, request_from_action
from shadow_reserve_v2 import SCORE_TOL
from native_interval_planner import continuation
from fast_interval_planner import first_action

PTR = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
INT = ct.c_int
DBL = ct.c_double
lib = ct.CDLL(str(HERE / "native.so"))
lib.continuation.argtypes = [PTR, INT, PTR, INT, *([DBL] * 7), PTR]
lib.continuation.restype = INT
lib.prepare.argtypes = [PTR, INT, *([DBL] * 5), PTR]
lib.prepare.restype = INT
lib.signed_target.argtypes = [PTR, INT, *([DBL] * 9)]
lib.signed_target.restype = DBL


def features(xs):
    return np.array([(x.load, x.pv, x.price, x.dt) for x in xs], np.float64).reshape(
        -1, 4
    )


def wear_cont(xs, b, N, v, fee):
    lev = np.linspace(0.0, b.capacity, N)
    val = np.empty(N)
    if (
        lib.continuation(
            features(xs),
            len(xs),
            lev,
            N,
            b.capacity / (N - 1),
            b.charge_kw,
            b.discharge_kw,
            b.eta_charge,
            b.eta_discharge,
            v,
            fee,
            val,
        )
        != 0
    ):
        raise ValueError("continuation")
    return lev, val


def wear_first(x, s, b, lev, val, fee):
    low = max(0.0, s - min(x.load, b.discharge_kw * x.dt) / b.eta_discharge)
    high = min(b.capacity, s + b.charge_kw * x.dt * b.eta_charge)
    kink = s + (x.pv - x.load) * (
        b.eta_charge if x.pv >= x.load else 1 / b.eta_discharge
    )
    ys = np.unique(np.clip(np.r_[lev, low, high, s, kink], low, high))
    charge = np.maximum(ys - s, 0.0) / b.eta_charge
    dis = np.maximum(s - ys, 0.0) * b.eta_discharge
    g = x.load - dis + charge
    if x.price >= 0:
        g = np.maximum(0.0, g - x.pv)
    scores = x.price * g + np.interp(ys, lev, val) + dis * fee
    idx = np.flatnonzero(scores <= np.min(scores) + SCORE_TOL)[-1]
    return action_for_transition(x, s, float(ys[idx]), b)


def signed_cont(xs, b):
    buf = np.empty((len(xs) * 3 + 4, 2), np.float64)
    n = lib.prepare(
        features(xs),
        len(xs),
        b.capacity,
        b.charge_kw,
        b.discharge_kw,
        b.eta_charge,
        b.eta_discharge,
        buf,
    )
    if n < 1:
        raise RuntimeError(n)
    return buf[:n].copy()


def signed_first(x, s, b, pieces):
    y = lib.signed_target(
        pieces,
        len(pieces),
        x.load,
        x.pv,
        x.price,
        x.dt,
        b.eta_charge,
        b.eta_discharge,
        b.charge_kw,
        b.discharge_kw,
        s,
    )
    low = (
        s
        if x.price < 0
        else max(
            0.0,
            s - min(max(0.0, x.load - x.pv), x.dt * b.discharge_kw) / b.eta_discharge,
        )
    )
    high = min(b.capacity, s + x.dt * b.charge_kw * b.eta_charge)
    if y < low - 1e-8 or y > high + 1e-8:
        raise AssertionError((x, s, y, low, high))
    y = min(high, max(low, y))
    if abs(y - s) < 1e-12:
        y = s
    return action_for_transition(x, s, y, b)


def original_table(book, t, b):
    return book.table(t, b, 501, 0.0)


class NewController:
    states = 501
    terminal_value = 0.0
    forecast_method = "weekday"
    name = "MPC"

    def __init__(self, book, mode, fee=0.0, current=None):
        self.book = book
        self.mode = mode
        self.fee = fee
        self.current = current

    def decide(self, ctx, b):
        start = time.perf_counter()
        assert ctx.history[-1].ready_at <= ctx.time
        k = int(ctx.time // 1800)
        s = ctx.soc
        xs = self.book.intervals(ctx.time)
        x = xs[0]
        if self.mode == "wear":
            key = ("wear", self.fee, k, b)
            if key not in self.book.values:
                self.book.values[key] = wear_cont(xs[1:], b, 501, 0.0, self.fee)
            a = wear_first(x, s, b, *self.book.values[key], self.fee)
        elif self.mode in ("signed-held", "signed-local"):
            key = ("signed", k, b)
            if key not in self.book.values:
                self.book.values[key] = signed_cont(xs[1:], b)
            # The signed-local version computes the first action only at the local layer on an instantaneous power sample.
            if self.mode == "signed-local":
                L, P = self.current(ctx.time)
                x = Interval(L * x.dt, P * x.dt, x.price, x.dt)
            a = signed_first(x, s, b, self.book.values[key])
        elif self.mode == "signed-greedy":
            q = (
                BatteryRequest(b.charge_kw, "grid_only")
                if x.price < 0
                else BatteryRequest(local_greedy=True)
            )
            return q, dict(
                decision_seconds=time.perf_counter() - start,
                forecast_seconds=0.0,
                forecast=[],
            )
        else:
            raise ValueError(self.mode)
        return request_from_action(a, x.dt, x.price), dict(
            decision_seconds=time.perf_counter() - start,
            forecast_seconds=0.0,
            forecast=[],
        )


def independent_solve(xs, b, s, lock=None):
    # Independently formulated linear program, nonnegative prices use residual load/PV.
    # Variables [end SOC, grid charge, solar charge, discharge]. No interval
    # has both solar excess and demand. Simultaneous grid cycling can be
    # removed without increasing cost, all negative periods ban discharge.
    from scipy.optimize import linprog

    n = len(xs)
    A = np.zeros((n, 4 * n))
    ub = A.copy()
    obj = np.zeros(4 * n)
    init = np.zeros(n)
    init[0] = s
    bounds = []
    base = 0.0
    for i, x in enumerate(xs):
        j = i * 4
        L = x.load if x.price < 0 else max(0.0, x.load - x.pv)
        excess = 0.0 if x.price < 0 else max(x.pv - x.load, 0.0)
        obj[j + 1] = x.price
        obj[j + 3] = -x.price
        base += x.price * L
        A[i, j : j + 4] = [1.0, -b.eta_charge, -b.eta_charge, 1 / b.eta_discharge]
        if i > 0:
            A[i, j - 4] = -1.0
        ub[i, j + 1 : j + 3] = 1
        bounds.extend(
            [
                (0, b.capacity),
                (0, None),
                (0, excess),
                (0, 0.0 if x.price < 0 else min(L, x.dt * b.discharge_kw)),
            ]
        )
    if lock is not None:
        bounds[0] = (lock, lock)
    r = linprog(
        obj,
        A_ub=ub,
        b_ub=[x.dt * b.charge_kw for x in xs],
        A_eq=A,
        b_eq=init,
        bounds=bounds,
        method="highs",
    )
    assert r.success
    return base + r.fun


def tests():
    rng = np.random.default_rng(20261218)

    def stim(n):
        return [
            Interval(
                float(rng.uniform(0, 4)),
                float(rng.uniform(0, 4)),
                float(rng.choice([-0.05, -0.1, 0, 0.08, 0.15, 0.2])),
                0.5,
            )
            for _ in range(n)
        ]

    err = lp = first = 0.0
    feecases = 0
    for rep in range(240):
        b = BatterySpec(
            float(rng.choice([3.0, 5.0, 15.0, 30.0])),
            float(rng.choice([2.5, 5.0])),
            float(rng.choice([2.0, 5.0])),
            0.95,
            0.95,
        )
        s = [0.0, b.capacity, float(rng.uniform(0, b.capacity))][rep % 3]
        xs = stim(int(rng.choice([1, 2, 5, 8, 24, 48])))
        if rep % 3 == 0:
            xs[0] = Interval(xs[0].load, xs[0].pv, -0.05, 0.5)
        y = s
        total = 0.0
        for k, x in enumerate(xs):
            part = signed_cont(xs[k + 1 :], b)
            assert abs(part[:, 0].sum() - b.capacity) < 1e-8 and np.all(
                np.diff(part[:, 1]) >= -1e-12
            )
            act = signed_first(x, y, b, part)
            if x.price < 0:
                assert act.discharge == 0 and act.direct == act.charge == 0
            else:
                assert abs(act.direct - min(x.load, x.pv)) <= 1e-8
            a = transition(x, y, act, b)
            y = a.end_soc
            total += a.cost
            if not k:
                firstend = y
        opt = independent_solve(xs, b, s)
        fixed = independent_solve(xs, b, s, firstend)
        lp = max(lp, abs(opt - total), abs(opt - fixed))
        assert lp < 1e-7, (rep, opt, total, lp)
        N = 17
        x = xs[0]
        v = 0.076 if rep % 2 else 0.0
        lev, base = continuation(xs[1:], b, N, v)
        levels, val = wear_cont(xs[1:], b, N, v, 0.0)
        assert np.array_equal(base, val) and first_action(
            x, s, b, lev, base
        ) == wear_first(x, s, b, levels, val, 0.0)
        if len(xs) > 8:
            continue
        for fee in [0.005, 0.02, 0.05, 0.10]:
            levels, val = wear_cont(xs[1:], b, N, v, fee)
            expected = -v * levels
            for step in reversed(xs[1:]):
                out = []
                for start in levels:
                    vals = []
                    for end, fut in zip(levels, expected):
                        if (
                            end - start > step.dt * b.charge_kw * b.eta_charge + 1e-10
                            or (start - end) * b.eta_discharge
                            > min(step.load, step.dt * b.discharge_kw) + 1e-10
                        ):
                            continue
                        a = action_for_transition(step, float(start), float(end), b)
                        vals.append(
                            transition(step, float(start), a, b).cost
                            + fee * a.discharge
                            + fut
                        )
                    out.append(min(vals))
                expected = np.array(out)
            err = max(err, float(max(abs(expected - val))))
            assert err < 1e-8, (rep, fee, err)
            act = wear_first(x, s, b, levels, val, fee)
            f = transition(x, s, act, b)
            paid = f.cost + fee * act.discharge + np.interp(f.end_soc, levels, expected)
            # Independent continuous first-action check, sample grid endpoints + densely spaced feasible states.
            low = max(0.0, s - min(x.load, b.discharge_kw * x.dt) / b.eta_discharge)
            high = min(b.capacity, s + b.charge_kw * x.dt * b.eta_charge)
            test = np.append(
                np.linspace(low, high, 5001),
                [s, *levels[(levels >= low) & (levels <= high)]],
            )
            d = np.maximum(0.0, s - test) * b.eta_discharge
            c = np.maximum(0.0, test - s) / b.eta_charge
            g = (
                x.load - d + c
                if x.price < 0
                else np.maximum(0.0, x.load - d + c - x.pv)
            )
            first = max(
                first,
                paid - min(g * x.price + fee * d + np.interp(test, levels, expected)),
            )
            assert first <= 1.001e-7
            feecases += 1
    checks = dict(
        utc=utc(),
        zero_fee_exact=240,
        fee_exhaustive=feecases,
        max_fee_error=err,
        max_first_action_score_excess=float(first),
        signed_LP=240,
        signed_max_objective_or_fixed_action_error=lp,
    )
    save("design/planner_preflight.json", checks)
    print(checks)


if __name__ == "__main__":
    tests()
