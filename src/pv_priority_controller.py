"""Explicit variant dispatch; no changes to released planners or PFG."""
import time
from household_controller import HouseholdController
from native_household_controller import ForecastBook as LegacyBook
from household_meter import request_from_action, STEP, HISTORY
from pv_priority_meter import replay_meter as replay_pv
from household_meter import replay_meter as replay_legacy
from pv_priority_planner import MODEL_VERSION, continuation, first_action

VARIANTS = {
    'PFG': ('none','legacy',False),
    'MPC-H': ('legacy','legacy',False),
    'MPC-PV': ('legacy','pv_priority',False),
    'MPC-PV-M': (MODEL_VERSION,'pv_priority',False),
    'SCR-H': ('legacy','legacy',True),
    'SCR-PV': ('legacy','pv_priority',True),
    'SCR-PV-M': (MODEL_VERSION,'pv_priority',True),
}


class ForecastBook(LegacyBook):
    def __init__(self,readings,bands,method='weekday',steps=1,model_version='legacy'):
        if model_version not in ('legacy',MODEL_VERSION):
            raise ValueError('unknown planning model')
        self.model_version=model_version
        super().__init__(readings,bands,method,steps)

    def table(self,t,b,states,v):
        if self.model_version=='legacy':
            return super().table(t,b,states,v)
        key=(MODEL_VERSION,t,b.capacity,b.charge_kw,b.discharge_kw,b.eta_charge,b.eta_discharge,states,v)
        if key not in self.values:
            start=time.perf_counter()
            self.values[key]=continuation(self.intervals(t)[1:],b,states,v)
            self.dp_build_seconds+=time.perf_counter()-start
            self.dp_build_count+=1
        return self.values[key]


class Controller(HouseholdController):
    def __init__(self,variant,states,v,book):
        if variant not in VARIANTS:
            raise ValueError('unknown ablation variant')
        planner,execution,protected=VARIANTS[variant]
        if book.model_version != ('legacy' if planner=='none' else planner):
            raise ValueError('planning cache/model mismatch')
        self.variant=variant
        self.execution=execution
        self.protected=protected
        super().__init__('PFG' if variant=='PFG' else 'MPC',states,v,book)

    def decide(self,ctx,b):
        if self.book.model_version=='legacy':
            return super().decide(ctx,b)
        start=time.perf_counter()
        k=int(ctx.time//STEP)
        if ctx.time!=k*STEP or ctx.history[-1].end!=ctx.time or ctx.history[0].start!=ctx.time-HISTORY*STEP:
            raise ValueError('causal context mismatch')
        if any(r.ready_at>ctx.time for r in ctx.history):
            raise ValueError('unreleased meter history')
        x=self.book.intervals(ctx.time)[0]
        levels,values=self.book.table(ctx.time,b,self.states,self.terminal_value)
        a=first_action(x,ctx.soc,b,levels,values)
        return request_from_action(a,x.dt,x.price),dict(
            forecast_seconds=0.,decision_seconds=time.perf_counter()-start,forecast=[],
            first_forecast_load_kwh=x.load,first_forecast_pv_kwh=x.pv,
            forecast_source='nonimplementable perfect forecast' if self.book.method=='perfect' else 'shared causal book',
            planning_model=MODEL_VERSION)


def replay_variant(readings,model,variant,book,*,states=501,initial_soc=0.,budget=1.,trace_decisions=True):
    controller=Controller(variant,states,model.v,book)
    certificate='repair' if controller.protected else None
    kwargs=dict(certificate=certificate,budget=budget if certificate else 0.,initial_soc=initial_soc,
                trace_decisions=trace_decisions,supervisory_steps=book.steps)
    executor=replay_legacy if controller.execution=='legacy' else replay_pv
    result=executor(readings,model,controller,**kwargs)
    result['variant']=variant
    result['planning_model']=book.model_version
    result['execution_model']=controller.execution
    return result
