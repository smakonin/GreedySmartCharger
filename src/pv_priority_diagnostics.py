"""Record requested/proposed/executed flows without changing execution."""
from household_meter import BatteryRequest,local_command
from pv_priority_meter import pv_priority_command


def annotate_execution(result,b):
    decisions={d['time']:d for d in result['decisions']}
    steps=sorted(decisions)
    cursor=0
    for event in result['trace']:
        while cursor+1<len(steps) and steps[cursor+1]<=event['start']:
            cursor+=1
        request=BatteryRequest(**decisions[steps[cursor]]['request'])
        i=int(event['start']//1800)
        interval=result['intervals'][i]
        load=2*interval['load_kwh'];pv=2*interval['pv_kwh'];price=interval['price']
        old=local_command(request,load,pv,price,event['soc_before'],b)
        new=pv_priority_command(request,load,pv,price,event['soc_before'],b)
        proposed=new if result['execution_model']=='pv_priority' else old
        actual=event['power']
        event.update(requested_battery_kw=request.kw,
            available_pv_kw=pv,requested_discharge_kw=max(0.,-request.kw),
            proposed_direct_pv_kw=proposed.direct,proposed_discharge_kw=proposed.discharge,
            proposed_grid_charge_kw=proposed.grid_charge,
            projected_discharge_reduction_kw=max(0.,-request.kw-proposed.discharge),
            unexecuted_discharge_request_kw=max(0.,-request.kw-actual['discharge']),
            unexecuted_charge_request_kw=max(0.,request.kw-actual['pv_charge']-actual['grid_charge']),
            same_state_pv_priority_direct_increase_kw=new.direct-old.direct,
            executed_battery_kw=actual['pv_charge']+actual['grid_charge']-actual['discharge'])
    # Duration uses the preserved timestamp difference. Collapsed events remain
    # in the trace and require the separate timestamp-rounding audit.
    hours=lambda e:(e['end']-e['start'])/3600
    return dict(direct_pv_kwh=sum(e['power']['direct']*hours(e) for e in result['trace']),
        pv_charge_kwh=sum(e['power']['pv_charge']*hours(e) for e in result['trace']),
        grid_charge_kwh=sum(e['power']['grid_charge']*hours(e) for e in result['trace']),
        unexecuted_discharge_request_kwh=sum(e['unexecuted_discharge_request_kw']*hours(e) for e in result['trace']),
        unexecuted_charge_request_kwh=sum(e['unexecuted_charge_request_kw']*hours(e) for e in result['trace']),
        fallback_duration_seconds=sum(e['end']-e['start'] for e in result['trace'] if e['fallback']),
        timestamp_collapsed_events=sum(e['end']==e['start'] for e in result['trace']))
