#!/usr/bin/env python3
"""Build, validate, freeze and explicitly run the fixed PV-priority ablation."""
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('GSC_BACKEND','native')
os.environ.setdefault('GSC_PV_BACKEND','native')


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def fresh(path):
    path=Path(path).resolve()
    if path.exists():raise FileExistsError('Preserving existing output: '+str(path))
    path.mkdir(parents=True);return path


def snapshot():
    files=[ROOT/'pv_priority.py',ROOT/'reproduce.py',ROOT/'requirements.txt']
    for group in ('src','tests','data/metadata','experiments/household-v3'):
        files.extend(p for p in (ROOT/group).glob('*') if p.is_file())
    for name in ('native-build.json','libcontinuation.dylib','libcontinuation.so',
                 'pv-priority-native-build.json','libpv_priority.dylib','libpv_priority.so'):
        path=ROOT/'.build'/name
        if path.exists():files.append(path)
    files.extend([ROOT/'provenance/release-files.json',ROOT/'data/raw/ausgrid.zip'])
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}


def environment():
    import numpy,scipy
    return dict(python=sys.version,python_executable=sys.executable,platform=platform.platform(),
                numpy=numpy.__version__,scipy=scipy.__version__,legacy_backend=os.environ['GSC_BACKEND'],
                pv_backend=os.environ['GSC_PV_BACKEND'],threads={k:os.environ[k] for k in
                ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS')})


def build():
    compiler=shutil.which(os.environ.get('CC','cc'))
    if not compiler:raise RuntimeError('C compiler unavailable')
    target=ROOT/'.build'/('libpv_priority.dylib' if sys.platform=='darwin' else 'libpv_priority.so')
    target.parent.mkdir(exist_ok=True)
    flags=['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC']
    command=[compiler,'-O3','-fno-fast-math','-ffp-contract=off',*flags,
             str(ROOT/'src/pv_priority_continuation.c'),'-o',str(target)]
    subprocess.run(command,check=True)
    write(ROOT/'.build/pv-priority-native-build.json',dict(command=command,
        compiler=subprocess.check_output([compiler,'--version'],text=True),at_utc=now(),
        source_sha256=sha(ROOT/'src/pv_priority_continuation.c'),binary_sha256=sha(target)))
    print('Matched planner built; legacy native library unchanged.')


def design(protocol,matrix):
    p=read(protocol)
    with Path(matrix).open() as stream:rows=list(csv.DictReader(stream))
    if p['version']!=1 or p['execution_preflight_passed'] or p['ablation_outcomes_observed']:
        raise ValueError('Expected original unexecuted planning protocol')
    if sha(matrix)!=p['planning_asset_sha256']['PV-priority-ablation-matrix.csv']:
        raise ValueError('Changed planned matrix')
    if len(rows)!=p['total_episode_logical_rows'] or len({r['row_id'] for r in rows})!=len(rows):
        raise ValueError('Changed matrix cardinality/identifiers')
    for name,digest in p['baseline_source_snapshot_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed legacy source: '+name)
    for name,digest in p['baseline_design_and_provenance_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed baseline design: '+name)
    cases=read(ROOT/'experiments/household-v3/cases.json')
    if {r['case_id'] for r in rows if r['group']=='primary'}!={c['case_id'] for c in cases}:
        raise ValueError('Primary cohort mismatch')
    return p,rows


def preflight(protocol,matrix,output):
    design(protocol,matrix)
    out=fresh(output);started=time.perf_counter()
    state=snapshot()
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1')
    report=dict(passed=False,started_at_utc=now(),source_and_input_sha256=state,
                environment=environment(),ablation_household_outcomes_observed=False,
                new_variants_tested_on='synthetic profiles only',stages=[])
    write(out/'preflight.json',report)
    commands=[('release_integrity',[sys.executable,str(ROOT/'reproduce.py'),'verify']),
              ('all_unit_tests',[sys.executable,'-m','unittest','discover','-s','tests','-v']),
              ('legacy_smoke',[sys.executable,str(ROOT/'reproduce.py'),'run','--mode','smoke',
                               '--case','A001_20120701','--workers','1','--output',str(out/'legacy-smoke')])]
    for name,command in commands:
        start=time.perf_counter()
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        report['stages'].append(dict(name=name,command=command,returncode=result.returncode,
                                    seconds=time.perf_counter()-start,log_sha256=sha(out/(name+'.log'))))
        write(out/'preflight.json',report)
        print(name,'passed' if not result.returncode else 'FAILED',flush=True)
        if result.returncode:raise RuntimeError('Preflight failed; preserved '+str(out/(name+'.log')))
    if state!=snapshot():raise RuntimeError('Source/input changed during preflight')
    report.update(passed=True,completed_at_utc=now(),seconds=time.perf_counter()-started,
                  legacy_regression=read(out/'legacy-smoke/metric-reproduction-check.json'),
                  protocol_sha256=sha(protocol),matrix_sha256=sha(matrix))
    write(out/'preflight.json',report)
    print('Preflight passed. No new household ablation outcomes were generated.')


def freeze(protocol,matrix,preflight_path,output):
    p,_=design(protocol,matrix)
    checked=read(preflight_path)
    if not checked['passed'] or checked['ablation_household_outcomes_observed']:
        raise ValueError('Passed, synthetic-only ablation preflight required')
    required=['release_integrity','all_unit_tests','legacy_smoke']
    if [s['name'] for s in checked['stages']]!=required or any(s['returncode'] for s in checked['stages']):
        raise ValueError('Incomplete preflight stages')
    if not checked['legacy_regression']['passed'] or checked['legacy_regression']['tolerance']!=1e-8:
        raise ValueError('Legacy smoke regression did not pass unchanged tolerance')
    log_dir=Path(preflight_path).parent
    for stage in checked['stages']:
        if sha(log_dir/(stage['name']+'.log'))!=stage['log_sha256']:
            raise ValueError('Preflight log changed: '+stage['name'])
    if checked['source_and_input_sha256']!=snapshot():raise ValueError('Implementation changed after preflight')
    if checked['environment']!=environment():raise ValueError('Runtime changed after preflight')
    if checked['protocol_sha256']!=sha(protocol) or checked['matrix_sha256']!=sha(matrix):
        raise ValueError('Design changed after preflight')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserving existing freeze')
    receipt=dict(protocol='PV-priority MPC ablation',protocol_version=1,implementation_version=1,
        frozen_at_utc=now(),preflight_passed=True,ablation_household_outcomes_observed=False,
        status='ready_for_explicit_execution',baseline_release_commit=p['baseline_release_commit'],
        baseline_source_preserved=True,source_and_input_sha256=snapshot(),environment=environment(),
        external_assets=[dict(path=str(Path(path).resolve()),sha256=sha(path)) for path in
                         (protocol,matrix,preflight_path,*[log_dir/(s['name']+'.log') for s in checked['stages']],
                          log_dir/'legacy-smoke/metric-reproduction-check.json')],
        protocol_path=str(Path(protocol).resolve()),matrix_path=str(Path(matrix).resolve()),
        preflight_path=str(Path(preflight_path).resolve()),
        stages_pending=['new_household_episode_matrix','same_state_probes','uncached_runtime','statistical_analysis'])
    write(output,receipt)
    print('Frozen implementation:',output)


def check_freeze(path):
    f=read(path)
    if not f.get('preflight_passed') or f.get('ablation_household_outcomes_observed'):
        raise ValueError('Invalid pre-execution freeze')
    current=snapshot()
    if current!=f['source_and_input_sha256']:
        changed=sorted(k for k in set(current)|set(f['source_and_input_sha256']) if current.get(k)!=f['source_and_input_sha256'].get(k))
        raise ValueError('Frozen implementation/input mismatch: '+', '.join(changed))
    if environment()!=f['environment']:raise ValueError('Frozen environment mismatch')
    for asset in f['external_assets']:
        if sha(asset['path'])!=asset['sha256']:raise ValueError('Frozen asset mismatch: '+asset['path'])
    return f


def execute(freeze_path,output):
    """Explicit opt-in only; no preflight or freeze call invokes this function."""
    frozen=check_freeze(freeze_path)
    with Path(frozen['matrix_path']).open() as stream:matrix=list(csv.DictReader(stream))
    from collections import defaultdict
    from ausgrid_interval_loader import load_case
    from physical_simulator import BatterySpec
    from household_meter import tariff_bands
    from household_liability_v2 import ExecutedLiability
    from household_artifacts import metrics,pack_result,verify_result
    from pv_priority_controller import ForecastBook,VARIANTS,replay_variant
    from pv_priority_diagnostics import annotate_execution
    import numpy as np
    grouped=defaultdict(list)
    for row in matrix:grouped[row['case_id']].append(row)
    cases={c['case_id']:c for c in read(ROOT/'experiments/household-v3/cases.json')}
    anchor=Path(output).resolve().parent
    while not anchor.exists():anchor=anchor.parent
    if shutil.disk_usage(anchor).free<8*1024**3:
        raise ValueError('At least 8 GiB free required before trace execution')
    out=fresh(output)
    shutil.copy2(freeze_path,out/'execution-freeze.json')
    shutil.copy2(frozen['matrix_path'],out/'execution-matrix.csv')
    write(out/'execution-started.json',dict(at_utc=now(),freeze_sha256=sha(freeze_path),
          logical_rows=len(matrix),scope='episode matrix only; probes/runtime/analysis are separate stages'))
    complete=[]
    try:
        for cid,rows in grouped.items():
            check_freeze(freeze_path)
            case=cases[cid];folder=out/'cases'/cid;folder.mkdir(parents=True)
            rr,source=load_case(ROOT,case['customer'],case['test_start'])
            np.savez_compressed(folder/'inputs.npz',load=np.array([r.load_kwh for r in rr]),pv=np.array([r.pv_kwh for r in rr]))
            books={};results=[]
            for row in rows:
                tariff=row['tariff'];variant=row['variant'];v=float(row['terminal_value']);states=int(row['states'])
                bands=tariff_bands(30,tariff)
                b=BatterySpec(float(row['capacity_kwh']),float(row['charge_kw']),float(row['discharge_kw']),float(row['eta_charge']),float(row['eta_discharge']))
                planner=VARIANTS[variant][0];planner='legacy' if planner=='none' else planner
                key=(tariff,row['forecast'],planner)
                if key not in books:books[key]=ForecastBook(rr,bands,row['forecast'],model_version=planner)
                model=ExecutedLiability(bands,b,v)
                r=replay_variant(rr,model,variant,books[key],states=states,initial_soc=float(row['initial_soc_kwh']),budget=float(row['episode_budget_cu']))
                cert='repair' if VARIANTS[variant][2] else None
                audit=verify_result(r,b,v,cert,float(row['episode_budget_cu']))
                mechanism=annotate_execution(r,b)
                config=dict(terminal_value=v)
                filename=row['row_id']+'.npz'
                digest=pack_result(folder/filename,r)
                record=dict(**row,status='ok',reused_physical_trajectory=False,metrics=metrics(r,b,config),
                            audit=audit,mechanism=mechanism,trace_file=filename,trace_sha256=digest)
                results.append(record)
                write(folder/'results.json',dict(case=case,source=source,rows=results,complete=False))
                del r
            write(folder/'results.json',dict(case=case,source=source,rows=results,complete=True))
            complete.append(cid)
            write(out/'progress.json',dict(completed_cases=len(complete),total_cases=len(grouped),last_case=cid))
            print(cid,'complete',flush=True)
        check_freeze(freeze_path)
        write(out/'execution-completion.json',dict(all_cases_complete=True,logical_rows=len(matrix),
            completed_cases=complete,at_utc=now(),probes_runtime_analysis_complete=False))
    except Exception as exc:
        write(out/'execution-completion.json',dict(all_cases_complete=False,completed_cases=complete,
              error=repr(exc),at_utc=now()))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('build')
    a=sub.add_parser('preflight');a.add_argument('--protocol',type=Path,required=True);a.add_argument('--matrix',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('freeze');a.add_argument('--protocol',type=Path,required=True);a.add_argument('--matrix',type=Path,required=True);a.add_argument('--preflight',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('check-freeze');a.add_argument('--freeze',type=Path,required=True)
    a=sub.add_parser('run');a.add_argument('--freeze',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='build':build()
    elif a.command=='preflight':preflight(a.protocol,a.matrix,a.output)
    elif a.command=='freeze':freeze(a.protocol,a.matrix,a.preflight,a.output)
    elif a.command=='check-freeze':check_freeze(a.freeze);print('Freeze verified; no controllers executed.')
    elif a.command=='run':execute(a.freeze,a.output)


if __name__=='__main__':main()
