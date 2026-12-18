"""Delay and randomized fallback tests using the amended event schedule."""

import math
from paths import TARIFFS, np, readcsv
from household_meter import (
    BatteryRequest,
    local_command,
    HISTORY,
    STEP,
    request_from_action,
)
from causal_replay import (
    plan_pair,
    exposure,
    rate,
    bounded_power,
    grid_rate,
    _snap,
)
from grid_model import Interval, Action, transition
from pv_priority_controller import ForecastBook
from native_interval_planner import first_action
import collections

DELAYS = (0, 1, 30, 60, 300)
NSEED = 20


def rates():
    rows = [
        x
        for x in readcsv("out/archive.csv")
        if x["variant"] == "SCR-H" and x["group"] == "primary"
    ]
    ans = {}
    for t in TARIFFS:
        sub = collections.defaultdict(list)
        for x in rows:
            if t == x["tariff"]:
                sub[int(x["customer"])].append(float(x["fallback_fraction"]))
        hh = {i: math.fsum(fracs) / len(fracs) for i, fracs in sub.items()}
        assert len(hh) == 138
        ans[t] = {str(i): math.fsum(hh[j] for j in hh if j != i) / 137 for i in hh}
        assert abs(np.mean(list(hh.values())) - np.mean(list(ans[t].values()))) < 1e-12
    return ans


def make_book(rr, m):
    bk = ForecastBook(rr, m.bands)
    cells = []
    for k in range(1440):
        t = k * STEP
        lev, val = bk.table(t, m.b, 501, 0.0)
        x = bk.intervals(t)[0]
        cells.append((x, lev, val))
    return cells


def vector(q):
    return (q.direct, q.pv_charge, q.discharge, q.grid_charge)


def flow(cmd, dt):
    return Action(*(u * dt / 3600 for u in vector(cmd)))


def draw_key(cid, t, i):
    return [20261218, int(cid[1:4]), int(cid[5:]), TARIFFS.index(t), i]


def replay(
    rr, m, cells, mode, *, delay=0, coin=0.0, seed=None, audit=False, trace=False
):
    b = m.b
    s = z = cost = ref = R = 0.0
    N = reject = 0
    maxR = 0.0
    maxT = 0.0
    bad = 0
    charge = discharge = peak = 0.0
    greedy = BatteryRequest(local_greedy=True)
    random = mode.startswith("random")
    if random:
        # Identical stream prefix for both fallbacks. No future states or outcomes are used.
        rng = np.random.Generator(np.random.PCG64(seed))
        u = rng.random(65536)
    else:
        assert mode == "delay" and delay in DELAYS
    rows = []
    badt = 0.0
    sumdt = 0.0
    sumreject = 0.0
    held = 0
    for k, (xf, levels, values) in enumerate(cells):
        real = rr[k + HISTORY]
        prev = rr[k + HISTORY - 1]
        t = k * STEP
        end = real.end
        L = 2 * real.load_kwh
        P = 2 * real.pv_kwh
        p = xf.price
        # First move uses the original forecast, actual physical SOC and announced tariff only.
        q = request_from_action(first_action(xf, s, b, levels, values), xf.dt, p)
        grid = 0.0
        stop = (
            t + delay
            if (prev.load_kwh != real.load_kwh or prev.pv_kwh != real.pv_kwh)
            else t
        )
        for count in range(512):
            if t >= end - 1e-9:
                break
            stale = t < stop - 1e-9
            if stale:
                O = 2 * prev.load_kwh
                V = 2 * prev.pv_kwh
                limit = stop
            else:
                O = L
                V = P
                limit = end
            obs = local_command(q, O, V, p, s, b)
            reference = local_command(greedy, O, V, p, z, b)
            proposed = plan_pair(obs, reference, O, V, s, z, b, limit - t)
            dt = (limit - t) if stale else proposed[0].duration
            if random:
                fallback = u[N] < coin
                branch = (
                    "copy"
                    if mode == "random-copy"
                    else m.fallback("repair", t, s, z)
                    if fallback
                    else None
                )
                if not fallback:
                    branch = None
                upper = None
            else:
                plan = plan_pair(obs, reference, O, V, s, z, b, dt)
                upper = exposure(plan, m, "repair", t, R, O, p)
                fallback = upper > 1.0
                branch = m.fallback("repair", t, s, z) if fallback else None
            # Once observed state plus reserve already exceeds the allowance, no proposal can pass.
            # Continue the chosen fallback until a physical event or update instead of scheduling an impossible action.
            out_of_set = bool(
                delay and fallback and R + m.value("repair", t, s, z) > 1.0
            )
            span = limit - t if out_of_set else dt
            selected = (
                plan_pair(obs, reference, O, V, s, z, b, span, branch)[0]
                if fallback
                else proposed[0]
            )
            # The actual inverter only enforces physical constraints on the chosen stale powers.
            # The benchmark is always the immediate PFG on the true profile, never the stale observer's approximation.
            if stale:
                actual = bounded_power(selected.power, L, P, s, b)
                truth = local_command(greedy, L, P, p, z, b)
                seg = plan_pair(actual, truth, L, P, s, z, b, limit - t)[0]
                if branch == "repair" and s < z:
                    rate_gap = rate(seg.power, b) - rate(seg.shadow_power, b)
                    if rate_gap > 0 and (z - s) / rate_gap < seg.duration:
                        from dataclasses import replace

                        seg = replace(seg, duration=(z - s) / rate_gap)
                if any(
                    abs(a - bb) > 1e-9
                    for a, bb in zip(vector(seg.power), vector(selected.power))
                ):
                    held += 1
            else:
                seg = selected
            dt = seg.duration
            ap = seg.power
            bp = seg.shadow_power
            a = flow(ap, dt)
            sf = flow(bp, dt)
            x = Interval(L * dt / 3600, P * dt / 3600, p, dt / 3600)
            rf = transition(x, z, sf, b)
            af = transition(x, s, a, b)
            if audit:
                for power, before, f in [(ap, s, af), (bp, z, rf)]:
                    assert abs(f.end_soc - before - rate(power, b) * dt) < 1e-8
                    assert abs(f.grid - grid_rate(power, L) * dt) < 1e-8
                    assert -1e-8 <= f.end_soc <= b.capacity + 1e-8 and f.grid >= -1e-8
            olds = s
            oldz = z
            s = _snap(af.end_soc, b)
            z = _snap(rf.end_soc, b)
            if branch == "repair" and abs(s - z) < 1e-11:
                s = z
            cost += af.cost
            ref += rf.cost
            R = cost - ref
            charge += a.charge + a.grid_charge
            discharge += a.discharge
            grid += af.grid
            N += 1
            reject += int(fallback)
            sumreject += dt * int(fallback)
            sumdt += dt
            if R > maxR:
                maxR = R
                maxT = t + dt
            if R > 1.0 + 1e-8:
                if not bad:
                    badt = t + dt
                bad += 1
            if trace:
                rows.append(
                    [
                        t,
                        dt,
                        L,
                        P,
                        O,
                        V,
                        p,
                        q.kw,
                        olds,
                        oldz,
                        *vector(ap),
                        *vector(bp),
                        s,
                        z,
                        af.cost,
                        rf.cost,
                        R,
                        int(fallback),
                        int(stale),
                    ]
                )
            t += dt
        else:
            raise RuntimeError(
                (
                    "failed saturation split",
                    mode,
                    delay,
                    seed,
                    k,
                    t,
                    s,
                    z,
                    R,
                    dt,
                    branch,
                    obs,
                    reference,
                )
            )
        assert abs(end - t) < 1e-8
        peak = max(peak, 2 * grid)
    assert abs(sumdt - 2592000) < 1e-5
    return dict(
        cost=cost,
        shadow_cost=ref,
        regret=R,
        max_regret=maxR,
        excess=max(0.0, maxR - 1),
        terminal_excess=max(0.0, R - 1),
        any_breach=int(maxR > 1 + 1e-8),
        end_breach=int(R > 1 + 1e-8),
        max_time_s=maxT,
        first_breach_end_s=badt,
        efc=(charge * b.eta_charge + discharge / b.eta_discharge) / (2 * b.capacity),
        peak_kw=peak,
        events=N,
        reject=reject,
        fallback_fraction=reject / N,
        fallback_time=sumreject / 2592000,
        charge_ac_kwh=charge,
        discharge_ac_kwh=discharge,
        final_soc=s,
        stale_clips=held,
    ), rows


def cell_list(cid):
    rr = []
    for t in TARIFFS:
        for d in DELAYS:
            rr.append((cid, t, "delay", d, -1))
        for mode in ("random-copy", "random-branch"):
            for i in range(NSEED):
                rr.append((cid, t, mode, 0, i))
    return rr
