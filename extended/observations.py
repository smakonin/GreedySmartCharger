"""Compare admission on a single actual SCR-H trajectory. No alternative trajectory is spliced into it."""

from pathlib import Path
from paths import SRC, arraydict, get, np, sha
from household_meter import BatteryRequest, local_command, tariff_bands
from causal_replay import plan_pair, exposure, coupled_power
from physical_simulator import BatterySpec
from household_liability_v2 import ExecutedLiability


def admissions(cid, tariff, file, target):
    model = ExecutedLiability(tariff_bands(30, tariff), BatterySpec())
    b = model.b
    iv, tr, d = arraydict(file, "intervals", "trace", "decisions")
    greedy = BatteryRequest(local_greedy=True)
    keys = ("direct", "pv_charge", "discharge", "grid_charge")
    rows = []
    worst = 0.0
    diag = get(SRC / "experiments/household-v3/diagnostic_matrix.json")
    chosen = (
        set(diag["runtime"]["decision_indices"])
        if int(cid[1:4]) in diag["households"]
        else set()
    )
    states = set()
    for i, start in enumerate(tr["start"]):
        t = float(start)
        k = int(t // 1800)
        # In the versioned replay a shadow event can end a segment early. Reconstruct the hypothetical proposal, not the realized fallback duration.
        initial = int(t == k * 1800 and k not in states)
        states.add(k)
        s = float(tr["soc_before"][i])
        z = float(tr["shadow_soc_before"][i])
        R = float(tr["regret"][i - 1]) if i else 0.0
        if initial:
            assert (
                abs(R - d["regret_before"][k]) < 1e-8
                and abs(s - d["soc"][k]) < 1e-8
                and abs(z - d["shadow_soc"][k]) < 1e-8
            )
        load = 2 * float(iv["load_kwh"][k])
        pv = 2 * float(iv["pv_kwh"][k])
        price = float(iv["price"][k])
        request = BatteryRequest(
            float(d["request.kw"][k]), "grid_only" if price < 0 else "pv_first"
        )
        cmd = local_command(request, load, pv, price, s, b)
        shadow = local_command(greedy, load, pv, price, z, b)
        proposed = plan_pair(cmd, shadow, load, pv, s, z, b, 1800 * (k + 1) - t)
        duration = proposed[0].duration
        plan = plan_pair(cmd, shadow, load, pv, s, z, b, duration)
        repair = float(tr["proposed_peak"][i])
        copy = exposure(plan, model, "copy", t, R, load, price)
        before = R + model.copy(t, s, z)
        # Recheck actual admission from stored proposal maximum. Recompute selected diagnostics and every new admission independently.
        assert repair <= copy + 1e-8 and (repair > 1) == bool(tr["fallback"][i]), (
            cid,
            tariff,
            k,
            i,
            repair,
            copy,
        )
        accept = repair <= 1.0
        extra = accept and copy > 1.0
        if extra or (initial and k in chosen) or i % 97 == 0:
            check = exposure(plan, model, "repair", t, R, load, price)
            worst = max(worst, abs(repair - check))
            assert abs(check - repair) < 1e-8 and (check <= 1) == accept
        copy_act = coupled_power(plan[0].shadow_power, s, z, b, "copy")
        diff = max(abs(getattr(copy_act, n) - getattr(plan[0].power, n)) for n in keys)
        if accept:
            assert all(
                abs(tr["power." + n][i] - getattr(plan[0].power, n)) < 1e-8
                for n in keys
            )
        rows.append(
            (
                t,
                initial,
                int(initial and k in chosen),
                R,
                before,
                copy,
                repair,
                diff,
                duration,
            )
        )
    data = np.asarray(rows)
    assert data[:, 1].sum() == 1440 and data[:, 2].sum() == len(chosen)
    target = Path(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        target,
        metrics=data,
        fields=[
            "time",
            "initial",
            "diagnostic",
            "R",
            "R_plus_K",
            "copy_peak",
            "repair_peak",
            "first_power_diff",
            "proposal_s",
        ],
    )
    summaries = []
    for label, sel in [
        ("event", np.ones(len(data), bool)),
        ("initial", data[:, 1] == 1),
        ("diagnostic", data[:, 2] == 1),
    ]:
        _, _, _, _, prior, copy, repair, power, _ = data[sel].T
        only = (repair <= 1) & (copy > 1)
        common = only & (prior <= 1)
        meaningful = only & (copy > 1 + 1e-8)
        changed = power > 1e-9
        summaries.append(
            dict(
                cid=cid,
                tariff=tariff,
                scope=label,
                count=len(copy),
                copy=int((copy <= 1).sum()),
                repair=int((repair <= 1).sum()),
                repair_only=int(only.sum()),
                reverse=int(((copy <= 1) & (repair > 1)).sum()),
                common=int(common.sum()),
                common_changes=int((common & changed).sum()),
                strict_1e8=int(meaningful.sum()),
                common_strict=int((meaningful & common).sum()),
                extra_diff=int((only & changed).sum()),
                already_out=int((only & (prior > 1)).sum()),
                prior_above=int((prior > 1).sum()),
                max_replay_residual=worst,
                record_sha=sha(target),
            )
        )
    return summaries
