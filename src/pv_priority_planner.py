"""PV-priority planning at nonnegative prices; signed-price mode is unchanged."""
import ctypes
import math
import os
from pathlib import Path
import sys
import numpy as np
from fast_interval_planner import range_min
from grid_dp import action_for_transition
from shadow_reserve_v2 import SCORE_TOL

MODEL_VERSION = 'pv_priority_nonnegative_v1'
_ROOT = Path(__file__).resolve().parents[1]
_BACKEND = os.environ.get('GSC_PV_BACKEND', 'native')
if _BACKEND not in ('native', 'python'):
    raise ValueError('GSC_PV_BACKEND must be native or python')
_LIB = None


def discharge_limit(x, b):
    demand = max(0., x.load-x.pv) if x.price >= 0 else x.load
    return min(demand, b.discharge_kw*x.dt)


def continuation_python(xs, b, states, terminal_value):
    levels = np.linspace(0., b.capacity, states)
    spacing = b.capacity/(states-1)
    value = -terminal_value*levels
    for x in reversed(xs):
        rcharge = min(states-1, math.floor(b.eta_charge*(b.charge_kw*x.dt+1e-10)/spacing))
        rdis = min(states-1, math.floor((discharge_limit(x,b)+1e-10)/b.eta_discharge/spacing))
        net = x.load-x.pv
        out = np.full(states, np.inf)
        for lo,hi,slope in ((0,rcharge,1/b.eta_charge),(-rdis,0,b.eta_discharge)):
            if x.price < 0:
                candidate = range_min(value+x.price*slope*levels,lo,hi)+x.price*(x.load-slope*levels)
            else:
                zero_to = math.floor(-net/(slope*spacing))
                zero = range_min(value,lo,min(hi,zero_to))
                active = range_min(value+x.price*slope*levels,max(lo,zero_to+1),hi)+x.price*(net-slope*levels)
                candidate = np.minimum(zero,active)
            out = np.minimum(out,candidate)
        value = out
    return levels,value


def continuation_native(xs, b, states, terminal_value):
    global _LIB
    if _LIB is None:
        path = _ROOT/'.build'/('libpv_priority.dylib' if sys.platform=='darwin' else 'libpv_priority.so')
        if not path.exists():
            raise RuntimeError('Build the matched planner with: python pv_priority.py build')
        _LIB = ctypes.CDLL(str(path))
        ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        _LIB.continuation.argtypes = [ptr,ctypes.c_int,ptr,ctypes.c_int,*([ctypes.c_double]*6),ptr]
        _LIB.continuation.restype = ctypes.c_int
    levels = np.linspace(0.,b.capacity,states)
    answer = np.empty(states,np.float64)
    values = np.asarray([(x.load,x.pv,x.price,x.dt) for x in xs],np.float64).reshape(-1,4)
    result = _LIB.continuation(values,len(xs),levels,states,b.capacity/(states-1),
                               b.charge_kw,b.discharge_kw,b.eta_charge,b.eta_discharge,terminal_value,answer)
    if result:
        raise RuntimeError('matched continuation error '+str(result))
    return levels,answer


def continuation(xs,b,states,terminal_value):
    if isinstance(states,bool) or not isinstance(states,int) or states < 2:
        raise ValueError('invalid planning grid')
    if not math.isfinite(terminal_value) or terminal_value < 0:
        raise ValueError('invalid terminal credit')
    return (continuation_native if _BACKEND=='native' else continuation_python)(xs,b,states,terminal_value)


def first_action(x,s,b,levels,value):
    lower = max(0.,s-discharge_limit(x,b)/b.eta_discharge)
    upper = min(b.capacity,s+b.charge_kw*x.dt*b.eta_charge)
    kink = s+(x.pv-x.load)*(b.eta_charge if x.pv>=x.load else 1/b.eta_discharge)
    targets = np.unique(np.clip(np.r_[levels,lower,upper,s,kink],lower,upper))
    delta = targets-s
    charge = np.maximum(delta,0.)/b.eta_charge
    discharge = np.maximum(-delta,0.)*b.eta_discharge
    grid = x.load-discharge+charge
    if x.price >= 0:
        grid = np.maximum(0.,grid-x.pv)
    scores = x.price*grid+np.interp(targets,levels,value)
    index = np.flatnonzero(scores<=np.min(scores)+SCORE_TOL)[-1]
    return action_for_transition(x,s,float(targets[index]),b)
