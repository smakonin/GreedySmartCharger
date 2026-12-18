"""Independent planning, physical allocation, causality and guard checks."""
import inspect
import math
import unittest
from dataclasses import asdict,replace
from unittest.mock import patch
import numpy as np
import household_meter as legacy_meter
import fast_interval_planner as legacy_planner
import native_interval_planner as legacy_native
import pv_priority_meter as pv_meter
import pv_priority_planner as planner
from pv_priority_controller import ForecastBook,Controller,VARIANTS,replay_variant
from physical_simulator import BatterySpec
from grid_model import Interval,transition
from household_artifacts import verify_result
from household_liability_v2 import ExecutedLiability
from household_meter import MeterReading,MeterContext,BatteryRequest,HISTORY,STEP,tariff_bands


def readings(days=1):
    result=[]
    for i in range(-HISTORY,days*48):
        hour=(i%48)/2
        load=.6+.7*(16<=hour<21)+.15*(i%3)
        pv=max(0.,2.4*math.sin((hour-6)*math.pi/12))
        result.append(MeterReading(i*STEP,(i+1)*STEP,load,pv,(i+1)*STEP))
    return result


def exhaustive_values(xs,b,states,v):
    """Enumerate all state transitions; construct physical imports independently."""
    levels=np.linspace(0.,b.capacity,states)
    values=-v*levels
    for x in reversed(xs):
        new=[]
        for start in levels:
            best=math.inf
            for end,tail in zip(levels,values):
                change=end-start
                charge=max(0.,change)/b.eta_charge
                discharge=max(0.,-change)*b.eta_discharge
                limit=min(b.discharge_kw*x.dt,max(0.,x.load-x.pv) if x.price>=0 else x.load)
                if charge>b.charge_kw*x.dt+1e-10 or discharge>limit+1e-10:
                    continue
                if x.price>=0:
                    direct=min(x.load-discharge,x.pv)
                    pv_charge=min(charge,max(0.,x.pv-direct))
                    grid=x.load-direct-discharge+charge-pv_charge
                else:
                    grid=x.load-discharge+charge
                best=min(best,x.price*grid+tail)
            new.append(best)
        values=np.array(new)
    return levels,values


class AllocationTests(unittest.TestCase):
    def test_prespecified_fixtures_and_zero_price(self):
        b=BatterySpec()
        for price in (0.,.08,.15):
            old=legacy_meter.local_command(BatteryRequest(-3),4,3,price,7,b)
            new=pv_meter.pv_priority_command(BatteryRequest(-3),4,3,price,7,b)
            self.assertEqual((old.direct,old.discharge),(1,3))
            self.assertEqual((new.direct,new.discharge),(3,1))
            self.assertEqual(pv_meter.pv_priority_command(BatteryRequest(-2),3,5,price,7,b).discharge,0)
            self.assertEqual(pv_meter.pv_priority_command(BatteryRequest(),3,5,price,7,b).pv_charge,0)
            q=pv_meter.pv_priority_command(BatteryRequest(4),4,1,price,7,b)
            self.assertEqual((q.direct,q.grid_charge),(1,4))
            q=pv_meter.pv_priority_command(BatteryRequest(4),1,4,price,7,b)
            self.assertEqual((q.direct,q.pv_charge,q.grid_charge),(1,3,1))

    def test_seeded_source_properties_and_physical_balance(self):
        rng=np.random.default_rng(2026100101)
        b=BatterySpec()
        for _ in range(1200):
            load,pv=rng.uniform(0,12,2)
            soc=float(rng.choice([0.,15.,rng.uniform(0,15)]))
            request=BatteryRequest(float(rng.uniform(-10,10)))
            price=float(rng.choice([0.,.08,.15,-.05]))
            old=legacy_meter.local_command(request,load,pv,price,soc,b)
            new=pv_meter.pv_priority_command(request,load,pv,price,soc,b)
            if price<0 or request.kw>=0:
                self.assertEqual(old,new)
            else:
                self.assertLessEqual(new.discharge,old.discharge)
                self.assertGreaterEqual(new.direct,old.direct)
                self.assertAlmostEqual(load-old.direct-old.discharge+old.grid_charge,
                                       load-new.direct-new.discharge+new.grid_charge)
            for cmd in (old,new):
                limits=[.5]
                if cmd.discharge:limits.append(soc*b.eta_discharge/cmd.discharge)
                if cmd.pv_charge+cmd.grid_charge:limits.append((b.capacity-soc)/(b.eta_charge*(cmd.pv_charge+cmd.grid_charge)))
                h=min(limits)
                if h<=0:continue
                x=Interval(load*h,pv*h,price,h)
                a=legacy_meter.Action(cmd.direct*h,cmd.pv_charge*h,cmd.discharge*h,cmd.grid_charge*h)
                f=transition(x,soc,a,b)
                self.assertLess(abs(f.balance_residual),1e-8)

    def test_legacy_executor_seam_is_only_declared_change(self):
        old=inspect.getsource(legacy_meter.replay_meter)
        new=inspect.getsource(pv_meter.replay_meter)
        new=new.replace('trace_decisions=True, supervisory_steps=1, execution_mode="pv_priority"):','trace_decisions=True, supervisory_steps=1):')
        new=new.replace('    if execution_mode not in ("legacy", "pv_priority"):raise ValueError("unknown execution mode")\n','')
        new=new.replace('cmd=(local_command if execution_mode == "legacy" else pv_priority_command)(request,load,pv,p,s,b)',
                        'cmd=local_command(request,load,pv,p,s,b)')
        self.assertEqual(old,new)


class PlannerTests(unittest.TestCase):
    def test_independent_exhaustive_continuation(self):
        rng=np.random.default_rng(2026100102)
        for _ in range(120):
            b=BatterySpec(float(rng.choice([2,5,15])),float(rng.choice([1,5])),float(rng.choice([1,5])),.95,.95)
            n=int(rng.choice([3,11,31]))
            xs=[Interval(float(rng.uniform(0,4)),float(rng.uniform(0,4)),float(rng.choice([-.05,0,.08,.15])),.5)
                for _ in range(int(rng.choice([1,3,8])))]
            v=float(rng.choice([0,.076,.1425]))
            a,ref=exhaustive_values(xs,b,n,v)
            z,actual=planner.continuation_python(xs,b,n,v)
            np.testing.assert_array_equal(a,z)
            np.testing.assert_allclose(ref,actual,rtol=0,atol=2e-12)

    def test_native_python_parity_at_registered_resolutions(self):
        rng=np.random.default_rng(2026100103)
        for _ in range(240):
            b=BatterySpec(float(rng.choice([5,15,30])),float(rng.choice([2.5,5,10])),float(rng.choice([2.5,5,10])),.95,.95)
            n=int(rng.choice([2,11,251,501]))
            xs=[Interval(float(rng.uniform(0,8)),float(rng.uniform(0,8)),float(rng.choice([-.05,0,.08,.15])),float(rng.choice([.5,1.])))
                for _ in range(int(rng.choice([0,1,8,48])))]
            v=float(rng.choice([0,.076,.1425]))
            a,ref=planner.continuation_python(xs,b,n,v)
            z,actual=planner.continuation_native(xs,b,n,v)
            np.testing.assert_array_equal(a,z)
            np.testing.assert_array_equal(ref,actual)

    def test_first_action_independent_scores_and_allocation(self):
        rng=np.random.default_rng(2026100104)
        b=BatterySpec()
        for _ in range(300):
            x=Interval(float(rng.uniform(0,5)),float(rng.uniform(0,5)),float(rng.choice([-.05,0,.08,.15])),.5)
            s=float(rng.choice([0.,15.,rng.uniform(0,15)]))
            levels=np.linspace(0,15,11);values=rng.uniform(-2,2,len(levels))
            a=planner.first_action(x,s,b,levels,values)
            flow=transition(x,s,a,b)
            limit=min(b.discharge_kw*x.dt,max(0,x.load-x.pv) if x.price>=0 else x.load)
            self.assertLessEqual(a.discharge,limit+1e-10)
            lo=max(0,s-limit/b.eta_discharge);hi=min(15,s+5*x.dt*b.eta_charge)
            kink=s+(x.pv-x.load)*(b.eta_charge if x.pv>=x.load else 1/b.eta_discharge)
            candidates=sorted(set(float(np.clip(t,lo,hi)) for t in [*levels,lo,hi,s,kink]))
            scores=[]
            for t in candidates:
                charge=max(t-s,0)/b.eta_charge;discharge=max(s-t,0)*b.eta_discharge
                direct=min(x.pv,x.load-discharge) if x.price>=0 else 0
                pvc=min(charge,max(x.pv-direct,0)) if x.price>=0 else 0
                grid=x.load-direct-discharge+charge-pvc
                scores.append(grid*x.price+float(np.interp(t,levels,values)))
            best=min(scores)
            target=max(t for t,c in zip(candidates,scores) if c<=best+1e-7)
            self.assertAlmostEqual(flow.end_soc,target,places=11)
            q=legacy_meter.request_from_action(a,x.dt,x.price)
            cmd=pv_meter.pv_priority_command(q,x.load/x.dt,x.pv/x.dt,x.price,s,b)
            for key,val in [('direct',a.direct),('pv_charge',a.charge),('discharge',a.discharge),('grid_charge',a.grid_charge)]:
                self.assertAlmostEqual(getattr(cmd,key)*x.dt,val,places=10)

    def test_negative_only_planning_and_tie_boundaries(self):
        b=BatterySpec()
        xs=[Interval(1,3,-.05,.5)]*48
        for n in (2,11,251,501):
            for v in (0,.076,.1425):
                a,x=planner.continuation_python(xs,b,n,v)
                z,y=legacy_planner.continuation(xs,b,n,v)
                np.testing.assert_array_equal(x,y)
                for soc in (0.,2.375,7.5,15.):
                    self.assertEqual(planner.first_action(xs[0],soc,b,a,x),legacy_planner.first_action(xs[0],soc,b,z,y))
        for n in (251,501):
            for price in (0.,.08,.15):
                for load,pv in ((0,0),(2.5,0),(0,2.5),(2.5,2.5)):
                    x=Interval(load,pv,price,.5)
                    levels,values=planner.continuation([x]*47,b,n,.1425)
                    for soc in (0.,2.375,7.5,15.):
                        a=planner.first_action(x,soc,b,levels,values)
                        self.assertLessEqual(a.discharge,max(0,load-pv)+1e-10)


class ControllerTests(unittest.TestCase):
    def test_mechanism_logging_does_not_change_physical_flows(self):
        from copy import deepcopy
        from pv_priority_diagnostics import annotate_execution
        rr=readings();b=BatterySpec();m=ExecutedLiability(tariff_bands(1,'tou'),b)
        book=ForecastBook(rr,m.bands)
        r=replay_variant(rr,m,'MPC-PV',book,states=11,initial_soc=3)
        old=deepcopy(r)
        mechanism=annotate_execution(r,b)
        for key in ('cost','final_soc','intervals','decisions'):self.assertEqual(old[key],r[key])
        for a,z in zip(old['trace'],r['trace']):
            for key in a:self.assertEqual(a[key],z[key])
            self.assertLessEqual(z['proposed_discharge_kw'],z['requested_discharge_kw']+1e-10)
        self.assertAlmostEqual(mechanism['pv_charge_kwh']+mechanism['grid_charge_kwh'],
                               sum(x['charge_ac_kwh'] for x in r['intervals']),places=8)
        verify_result(r,b,0,None,0)

    def test_model_cache_cannot_cross_variants(self):
        rr=readings();bands=tariff_bands(1)
        old=ForecastBook(rr,bands);new=ForecastBook(rr,bands,model_version=planner.MODEL_VERSION)
        Controller('MPC-H',501,0,old);Controller('MPC-PV',501,0,old);Controller('MPC-PV-M',501,0,new)
        with self.assertRaisesRegex(ValueError,'cache/model'):Controller('MPC-PV-M',501,0,old)
        with self.assertRaisesRegex(ValueError,'cache/model'):Controller('MPC-PV',501,0,new)
        old.table(0,BatterySpec(),11,0);new.table(0,BatterySpec(),11,0)
        self.assertTrue(all(k[0]==planner.MODEL_VERSION for k in new.values))
        self.assertTrue(set(old.values).isdisjoint(new.values))

    def test_future_meter_mutation_does_not_change_causal_requests(self):
        rr=readings(2);other=list(rr)
        for i in range(HISTORY,len(other)):other[i]=replace(other[i],load_kwh=9,pv_kwh=8)
        for variant in VARIANTS:
            model_version=planner.MODEL_VERSION if variant.endswith('-M') else 'legacy'
            books=[ForecastBook(x,tariff_bands(2),model_version=model_version) for x in (rr,other)]
            ctx=MeterContext(0,7.5,tuple(rr[:HISTORY]),172800,tariff_bands(2))
            requests=[Controller(variant,11,0,bk).decide(ctx,BatterySpec())[0] for bk in books]
            self.assertEqual(*requests)
            np.testing.assert_array_equal(books[0].pred[0],books[1].pred[0])
        delayed=list(rr);delayed[HISTORY-1]=replace(delayed[HISTORY-1],ready_at=1)
        with self.assertRaises(ValueError):ForecastBook(delayed,tariff_bands(2))
        gap=rr[:20]+rr[21:]
        with self.assertRaises(ValueError):ForecastBook(gap,tariff_bands(2))

    def test_legacy_dispatch_and_independent_shadow(self):
        from household_controller import HouseholdController
        rr=readings();b=BatterySpec();m=ExecutedLiability(tariff_bands(1,'signed'),b)
        book=ForecastBook(rr,m.bands)
        pfg=replay_variant(rr,m,'PFG',book,states=11,initial_soc=3)
        for variant in ('MPC-H','SCR-H'):
            cert='repair' if variant.startswith('SCR') else None
            ref=legacy_meter.replay_meter(rr,m,HouseholdController('MPC',11,0,book),certificate=cert,budget=1 if cert else 0,initial_soc=3)
            new=replay_variant(rr,m,variant,book,states=11,initial_soc=3)
            for key in ('intervals','trace','cost','final_soc','efc','peak_half_hour_import_kw','max_prefix_exposure'):
                self.assertEqual(ref[key],new[key])
            self.assertAlmostEqual(new['shadow_cost'],pfg['cost'])
            self.assertAlmostEqual(new['shadow_final_soc'],pfg['final_soc'])

    def test_all_variants_accounting_and_projection_before_guard(self):
        rr=readings(2);b=BatterySpec(5,5,5,.95,.95)
        for tariff in ('flat','tou','signed'):
            m=ExecutedLiability(tariff_bands(2,tariff),b)
            books={model:ForecastBook(rr,m.bands,model_version=model) for model in ('legacy',planner.MODEL_VERSION)}
            pfg=replay_variant(rr,m,'PFG',books['legacy'],states=11,initial_soc=2)
            for variant in VARIANTS:
                model=planner.MODEL_VERSION if variant.endswith('-M') else 'legacy'
                captured=[];real=pv_meter.select_plan
                def capture(cmd,shadow,sample,*args,**kw):
                    captured.append((cmd,sample))
                    return real(cmd,shadow,sample,*args,**kw)
                with patch.object(pv_meter,'select_plan',capture):
                    r=replay_variant(rr,m,variant,books[model],states=11,initial_soc=2)
                verify_result(r,b,0,'repair' if variant.startswith('SCR') else None,1 if variant.startswith('SCR') else 0)
                self.assertAlmostEqual(r['shadow_cost'],pfg['cost'])
                self.assertAlmostEqual(r['shadow_final_soc'],pfg['final_soc'])
                self.assertEqual(r['intervals'][47]['end_soc'],r['decisions'][48]['soc'])
                self.assertEqual(r['intervals'][47]['regret_after'],r['decisions'][48]['regret_before'])
                if variant in ('SCR-PV','SCR-PV-M'):
                    self.assertTrue(captured)
                    for cmd,sample in captured:
                        if sample.price>=0:self.assertLessEqual(cmd.discharge,max(0,sample.load_kw-sample.pv_kw)+1e-10)

    def test_adversarial_guards_budgets_endpoints_and_interrupts(self):
        class Adversarial:
            name='MPC';states=11;forecast_method='weekday'
            def __init__(self,v):self.terminal_value=v
            def decide(self,ctx,b):
                # Alternate expensive grid charging and over-discharge proposals.
                q=5 if (ctx.time//STEP)%3 else -5
                return BatteryRequest(q,'grid_only' if legacy_meter.known_price(ctx.price_bands,ctx.time)<0 else 'pv_first'),dict(decision_seconds=0,forecast_seconds=0,forecast=[])
        rr=readings(2);b=BatterySpec(3,5,5,.95,.95)
        fallback=0
        for v in (0,.076,.1425):
            m=ExecutedLiability(tariff_bands(2,'signed'),b,v)
            for beta in (0.,1.):
                r=pv_meter.replay_meter(rr,m,Adversarial(v),certificate='repair',budget=beta,initial_soc=1.5)
                verify_result(r,b,v,'repair',beta)
                self.assertLessEqual(r['max_prefix_exposure'],beta+1e-8)
                self.assertLessEqual(r['terminal_adjusted_difference'],beta+1e-8)
                fallback+=sum(x['fallback'] for x in r['trace'])
                for x in r['trace']:
                    regret_before=x['regret']-x['cost']+x['shadow_cost']
                    for f in (.25,.5,.75,1):
                        exposure=regret_before+f*(x['cost']-x['shadow_cost'])+m.value('repair',x['start']+f*(x['end']-x['start']),
                            x['soc_before']+f*(x['soc']-x['soc_before']),x['shadow_soc_before']+f*(x['shadow_soc']-x['shadow_soc_before']))
                        self.assertLessEqual(exposure,beta+1e-8)
        self.assertGreater(fallback,0)


if __name__=='__main__':unittest.main()
