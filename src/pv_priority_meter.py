"""Versioned replay seam; baseline replay and PFG shadow are unchanged.

The body is copied from household_meter.replay_meter with only an explicit
allocator selector and its validation added. A source-structure test verifies
that restriction. Negative prices and fallback are deliberately unchanged.
"""
import math,time
from dataclasses import asdict
from household_meter import (STEP,HISTORY,MeterContext,BatteryRequest,known_price,local_command)
from causal_replay import (PowerCommand,Sample,plan_pair,select_plan,rate,_snap)
from grid_model import Action,Interval,transition


def pv_priority_command(request,load,pv,price,soc,b):
    if request.local_greedy or price < 0:
        return local_command(request,load,pv,price,soc,b)
    direct=min(load,pv)
    charge=min(max(0.,request.kw),b.charge_kw) if soc < b.capacity else 0.
    discharge=min(max(0.,-request.kw),b.discharge_kw,max(0.,load-direct)) if soc > 0 else 0.
    pvc=min(max(0.,pv-direct),charge)
    return PowerCommand(direct,pvc,discharge,max(0.,charge-pvc))


def replay_meter(readings, model, controller, *, certificate=None, budget=0., initial_soc=0.,
                 trace_decisions=True, supervisory_steps=1, execution_mode="pv_priority"):
    """One continuous episode; rolling forecast horizon never resets accounting.

    Source readings may include unavailable future observations; supervisors only
    get an immutable completed 28-day slice. Local inputs use private interval
    reconstruction. The analytical guard checks every prefix to the next event,
    with a maximum 30-minute commitment and immediate profile/SOC interrupts.
    """
    if execution_mode not in ("legacy", "pv_priority"):raise ValueError("unknown execution mode")
    if supervisory_steps not in (1,2):raise ValueError('supervision must be half-hourly or hourly')
    if certificate not in (None,'global','copy','repair') or (certificate and controller.name!='MPC'):
        raise ValueError('only the matched MPC proposal can be shielded')
    if not math.isfinite(budget) or budget<0 or not math.isfinite(initial_soc) or not 0<=initial_soc<=model.b.capacity:
        raise ValueError('invalid episode accounting')
    if model.v!=controller.terminal_value:
        raise ValueError('planner/certificate endpoint value mismatch')
    if any(b.low!=b.high for b in model.bands):raise ValueError('unknown tariff')
    if (model.end-model.start)%STEP or any((b.end-model.start)%STEP for b in model.bands):
        raise ValueError('unaligned tariff or episode endpoint')
    if any(a.end!=b.start for a,b in zip(readings,readings[1:])):
        raise ValueError('meter gaps, duplicates or out-of-order intervals')
    expected_start=model.start-HISTORY*STEP
    if not readings or readings[0].start!=expected_start or readings[-1].end!=model.end:
        raise ValueError('exact history and episode coverage required')
    b=model.b;s=z=initial_soc;cost=basecost=0.;regret=0.
    trace=[];decisions=[];intervals=[];times=[];forecast_times=[];local_times=[]
    total_start=time.perf_counter();max_balance=0.
    for index in range(HISTORY,len(readings)):
        meter=readings[index];t=meter.start
        # Delayed readings stay unavailable, causing an explicit input failure instead
        # of interpolation. The current meter itself is never in this tuple.
        history=tuple(readings[index-HISTORY:index])
        if any(r.ready_at>t for r in history):raise ValueError('unreleased meter history')
        if (index-HISTORY)%supervisory_steps==0:
            ctx=MeterContext(t,s,history,model.end,model.bands)
            request,meta=controller.decide(ctx,b)
            if not isinstance(request,BatteryRequest):raise TypeError('policy must return BatteryRequest')
            times.append(meta['decision_seconds']);forecast_times.append(meta['forecast_seconds'])
            decision=dict(time=t,soc=s,shadow_soc=z,regret_before=regret,
                          history_start=history[0].start,latest_meter_end=history[-1].end,
                          latest_meter_ready_at=history[-1].ready_at,
                          planning_end=min(model.end,t+86400),true_episode_end=model.end,
                          request=asdict(request),**meta)
            if trace_decisions:decisions.append(decision)
        load=meter.load_kwh/.5;pv=meter.pv_kwh/.5;p=known_price(model.bands,t)
        row=dict(start=t,end=meter.end,load_kwh=meter.load_kwh,pv_kwh=meter.pv_kwh,price=p,
                 cost=0.,shadow_cost=0.,import_kwh=0.,shadow_import_kwh=0.,charge_ac_kwh=0.,
                 discharge_ac_kwh=0.,curtailment_kwh=0.,loss_kwh=0.,start_soc=s,start_shadow_soc=z)
        local_start=time.perf_counter()
        for _ in range(32):
            if t>=meter.end-1e-9:break
            cmd=(local_command if execution_mode == "legacy" else pv_priority_command)(request,load,pv,p,s,b)
            shadow=local_command(BatteryRequest(local_greedy=True),load,pv,p,z,b)
            proposed=plan_pair(cmd,shadow,load,pv,s,z,b,meter.end-t)
            # Refresh source allocation at the earliest actual/shadow SOC event.
            commitment=proposed[0].duration
            if certificate is None:
                plan=proposed;info=dict(fallback=False,branch=None,proposed_peak=None,accepted_peak=None)
            else:
                sample=Sample(t,load,pv,p,t)  # synthesized local signal, not a source receipt
                plan,info=select_plan(cmd,shadow,sample,s,z,model,certificate,t,commitment,regret,budget)
            seg=plan[0];dt=seg.duration
            ap,bp=seg.power,seg.shadow_power
            x=Interval(load*dt/3600,pv*dt/3600,p,dt/3600)
            action=lambda q:Action(q.direct*dt/3600,q.pv_charge*dt/3600,q.discharge*dt/3600,q.grid_charge*dt/3600)
            a=action(ap);sf=transition(x,z,action(bp),b);af=transition(x,s,a,b)
            peak=(None if certificate is None else model.max_along(certificate,t,dt,s,rate(ap,b),z,rate(bp,b),regret,(af.cost-sf.cost)/dt))
            before_s,before_z=s,z;s=_snap(af.end_soc,b);z=_snap(sf.end_soc,b)
            if info['branch']=='repair' and abs(s-z)<1e-11:s=z
            cost+=af.cost;basecost+=sf.cost;regret=cost-basecost
            phi=None if certificate is None else model.value(certificate,t+dt,s,z)
            if certificate is not None and (peak>budget+1e-8 or regret+phi>budget+1e-8):
                raise AssertionError('executed interval prefix guarantee failed')
            trace.append(dict(start=t,end=t+dt,soc_before=before_s,shadow_soc_before=before_z,soc=s,shadow_soc=z,
                              power=asdict(ap),shadow_power=asdict(bp),grid_kwh=af.grid,shadow_grid_kwh=sf.grid,
                              cost=af.cost,shadow_cost=sf.cost,regret=regret,liability=phi,segment_peak=peak,**info))
            for key,value in [('cost',af.cost),('shadow_cost',sf.cost),('import_kwh',af.grid),('shadow_import_kwh',sf.grid),
                               ('charge_ac_kwh',a.charge+a.grid_charge),('discharge_ac_kwh',a.discharge),
                               ('curtailment_kwh',af.curtailed),('loss_kwh',af.loss)]:row[key]+=value
            max_balance=max(max_balance,abs(af.balance_residual),abs(sf.balance_residual));t+=dt
        else:raise AssertionError('too many local physical events')
        row.update(end_soc=s,end_shadow_soc=z,regret_after=regret,peak_interval_average_kw=row['import_kwh']/.5)
        intervals.append(row);local_times.append(time.perf_counter()-local_start)
    terminal=regret-model.v*(s-z)
    if certificate is not None and terminal>budget+1e-8:raise AssertionError('true-endpoint guarantee failed')
    import numpy as np
    timing=lambda a:dict(total=math.fsum(a),median=float(np.median(a)),p95=float(np.quantile(a,.95)))
    charge=math.fsum(r['charge_ac_kwh'] for r in intervals);discharge=math.fsum(r['discharge_ac_kwh'] for r in intervals)
    return dict(controller=controller.name if certificate is None else 'SCR-'+certificate,certificate=certificate,
        budget=budget,initial_soc=initial_soc,final_soc=s,shadow_final_soc=z,cost=cost,shadow_cost=basecost,
        objective=cost-model.v*(s-initial_soc),shadow_objective=basecost-model.v*(z-initial_soc),
        regret=regret,terminal_adjusted_difference=terminal,max_balance_residual=max_balance,
        efc=(b.eta_charge*charge+discharge/b.eta_discharge)/(2*b.capacity),
        peak_half_hour_import_kw=max(r['peak_interval_average_kw'] for r in intervals),
        max_prefix_exposure=max((r['segment_peak'] for r in trace if r['segment_peak'] is not None),default=None),
        decisions=decisions,intervals=intervals,trace=trace,
        timing_seconds=dict(supervisor=timing(times),forecast=timing(forecast_times),local_with_independent_shadow=timing(local_times),
                            total=time.perf_counter()-total_start),
        provenance='caller supplied; local power and instantaneous feedback are simulated',
        endpoint=model.end,states=controller.states,forecast_method=controller.forecast_method)
