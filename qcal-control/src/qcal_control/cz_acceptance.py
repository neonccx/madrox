"""Experimenter acceptance against explicit independent CZ criteria.

Acceptance covers phase, nominal leakage and random-circuit behavior, not an
isolated CZ fidelity. Export does not change the acquisition policy or install
an enabled profile. Actual thresholds must come from the experimenter.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from .gates import finite,CZPulse
from .cz_waveforms import NATIVE_CZ_REVISION
from .storage import read_json,write_json,now

KEYS={'max_phase_error_rad','max_local_phase_error_rad','min_visibility',
      'max_leakage_upper95','min_qutrit_assignment','min_xeb_lower95',
      'min_circuits_per_depth','min_independent_seeds'}


def evaluate(reports,criteria):
    if set(criteria)!=KEYS:raise ValueError('all independent acceptance criteria must be explicit: '+', '.join(sorted(KEYS)))
    c={k:finite(v,k) for k,v in criteria.items()}
    for k in ('min_visibility','max_leakage_upper95','min_qutrit_assignment','min_xeb_lower95'):
        if not 0<c[k]<=1:raise ValueError(k+' must be in (0,1]')
    if any(not 0<c[k]<math.pi for k in ('max_phase_error_rad','max_local_phase_error_rad')):
        raise ValueError('phase error tolerances must be in (0,pi)')
    for k,lo in (('min_circuits_per_depth',4),('min_independent_seeds',2)):
        if type(criteria[k]) is not int or criteria[k]<lo:raise ValueError(k+' requires an explicit integer >= '+str(lo))
    checks=[]
    def check(name,ok,detail=''):checks.append(dict(name=name,passed=bool(ok),detail=detail))
    def number(value,name,low=None,high=None):
        v=finite(value,name)
        if (low is not None and v<low) or (high is not None and v>high):raise ValueError(name+' outside physical/statistical range')
        return v
    def fringe(branches):
        return isinstance(branches,list) and len(branches)==2 and all(
            f.get('identifiable') is True and number(f.get('visibility'),'visibility',0,1+1e-8)>=c['min_visibility'] for f in branches)
    eligible=[]
    for identifier,r in reports:
        good=r.get('complete') and r.get('status')=='characterized'
        check('complete identifiable evidence: '+identifier,good)
        if good:eligible.append(r)
    validation=[r for r in eligible if r['experiment']=='pair.cz_validate']
    leakage=[r for r in eligible if r['experiment']=='pair.cz_leakage']
    xeb=[r for r in eligible if r['experiment']=='pair.cz_xeb']
    check('compensated bidirectional validation present',len(validation)==1)
    check('independent qutrit leakage present',len(leakage)==1)
    if len(validation)==1:
        r=validation[0];directions=r.get('compensated_validation',{});locals_=r.get('local_phase',{})
        check('both conditional directions and local phases present',len(directions)==2 and set(directions)==set(locals_))
        for target,v in directions.items():
            from .analysis import wrap_phase
            p=v['conditional_phase'];phi=number(p['conditional_phase_rad'],'conditional phase',-math.pi,math.pi)
            distance=number(p['distance_to_pi_rad'],'distance to pi',0,math.pi)
            if not math.isclose(distance,abs(wrap_phase(phi-math.pi)),rel_tol=0,abs_tol=1e-9):
                raise ValueError('declared distance differs from measured conditional phase')
            error=distance+1.96*number(p['phase_se_rad'],'conditional phase SE',0)
            check(target+' conditional phase + 95% uncertainty',p['identifiable'] and error<=c['max_phase_error_rad'])
            check(target+' conditional fringe visibility',fringe(v['branch_fits']))
        for target,p in locals_.items():
            error=abs(number(p['local_z_phase_rad'],'local phase',-math.pi,math.pi))+1.96*number(p['phase_se_rad'],'local phase SE',0)
            check(target+' residual local phase + 95% uncertainty',p['identifiable'] and error<=c['max_local_phase_error_rad'])
            check(target+' local fringe visibility',fringe(p['branch_fits']))
    if len(leakage)==1:
        r=leakage[0];rows=[x for x in r.get('rows',[]) if x.get('role')=='signal']
        q=r.get('qutrit_readout',{})
        check('three-state reference separation',r.get('leakage_measured') is True and
              q.get('held_out') is True and q.get('readout_separated') is True and
              number(q.get('worst_state_assignment',0),'qutrit assignment',0,1)>=c['min_qutrit_assignment'])
        check('four input states and zero/one-gate controls',
            {(row.get('prepared_bits'),row.get('repetitions')) for row in rows}>=
            {(b,m) for b in ('00','01','10','11') for m in (0,1)})
        from .cz_analysis import binomial_interval95
        upper_bounds=[]
        for row in rows:
            probability=number(row.get('nominal_leakage'),'nominal leakage',0,1)
            number(row.get('leakage_se'),'leakage SE',0)
            shots=row.get('qutrit_shots',row.get('shots'))
            upper_bounds.append(binomial_interval95(probability,shots)[1])
        check('measured leakage Wilson upper bound',bool(rows) and all(v<=c['max_leakage_upper95'] for v in upper_bounds))
    seeds={r.get('seed') for r in xeb}
    check('independent random seeds',all(type(s) is int and 0<=s<2**32 for s in seeds) and len(seeds)>=c['min_independent_seeds'])
    for r in xeb:
        estimates=r.get('metrics',{}).get('xeb_by_depth',[])
        check('XEB multiple depths, adequate random circuits',len({p['circuit_depth'] for p in estimates})>=2 and
              all(type(p['circuit_depth']) is int and p['circuit_depth']>=1 and type(p['circuits']) is int and p['circuits']>=c['min_circuits_per_depth'] for p in estimates))
        check('circuit XEB lower 95% bound',bool(estimates) and all(p.get('xeb_se') is not None and
              number(p['xeb'],'XEB score')-1.96*number(p['xeb_se'],'XEB SE',0)>=c['min_xeb_lower95'] for p in estimates))
    return dict(passed=all(row['passed'] for row in checks),checks=checks,criteria=criteria,
        acceptance_scope='declared phase/leakage/circuit-XEB criteria',gate_fidelity_measured=False,
        caveat='Nominal qutrit populations include SPAM; circuit XEB is not isolated CZ process fidelity.')


def qualify(root,workflow,sessions,criteria,reviewer):
    from .cz_workflow import load_workflow,workflow_status,verify_run,_compensation_status,_prerequisite_valid,fingerprint,_check_operating_point
    from .cz_analysis import summarize
    if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError('experimenter reviewer required')
    state=load_workflow(root,workflow);status=workflow_status(root,workflow)
    if status['missing_prerequisites'] or _compensation_status(root,state)!='current':
        raise ValueError('current physical prerequisites and compensated candidate required')
    if not _prerequisite_valid(root,state['prerequisites'].get('qutrit_preparation',{}),fingerprint(state['context'])):
        raise ValueError('independently checked qutrit preparation required')
    names=[str(Path(p).resolve()) for p in sessions]
    if len(set(names))!=len(names):raise ValueError('acceptance sessions must be distinct')
    reports=[];sources=[];used_tasks=set();used_raw=set()
    for name in names:
        entry=next((r for r in status['runs'] if r['path']==name),None)
        if not entry or entry['evidence_status']!='current':raise ValueError('acceptance requires current complete workflow evidence')
        directory,run,plan=verify_run(root,name);interface=read_json(directory/'interface.json')
        if plan.get('compiler_revision')!=NATIVE_CZ_REVISION:raise ValueError('acceptance source compiler revision differs from current native contract')
        _check_operating_point(state['context'],read_json(directory/'snapshot.json')['devices'],state['qubits'])
        if plan.get('purpose')!='independent_validation':raise ValueError('acceptance data must be planned as independent_validation')
        from .provenance import acquisition_origin
        if acquisition_origin(plan,run,interface)!='real':
            raise ValueError('real native acceptance acquisitions required')
        if plan['experiment'] not in ('pair.cz_validate','pair.cz_leakage','pair.cz_xeb'):
            raise ValueError('only independent compensated phase, leakage and XEB evidence allowed')
        if not run['records'] or any(not r['analysis'].get('accepted_shape') or not r['analysis'].get('native_task_id') for r in run['records']):
            raise ValueError('accepted native task/shot evidence required')
        for record in run['records']:
            task=record['analysis']['native_task_id'];digest=record['sha256']
            if task in used_tasks or digest in used_raw:raise ValueError('reused task/raw evidence cannot count as independent acquisition')
            used_tasks.add(task);used_raw.add(digest)
        report=summarize(plan,run['records'],directory);report['seed']=plan['scan'].get('seed')
        reports.append((directory.name,report))
        hashes=dict(run['checksums']);hashes['run.json']=hashlib.sha256((directory/'run.json').read_bytes()).hexdigest()
        hashes['interface.json']=hashlib.sha256((directory/'interface.json').read_bytes()).hexdigest()
        for r in run['records']:
            hashes[r['raw']]=r['sha256'];sidecar=Path(r['raw']).with_suffix('.json')
            hashes[str(sidecar)]=hashlib.sha256((directory/sidecar).read_bytes()).hexdigest()
        sources.append(dict(session=name,checksums=hashes))
    result=evaluate(reports,criteria)
    write_json(Path(workflow).parent/'acceptance-report.json',dict(**result,reviewer=reviewer,reviewed_at=now(),sources=sources))
    if not result['passed']:raise ValueError('independent acceptance criteria failed; inspect acceptance-report.json')
    profile=dict(enabled=False,gate_verified=True,pulse=CZPulse.from_dict(state['pulse']).to_dict(),
        provenance=dict(workflow_id=state['workflow_id'],workflow_context_id=status['workflow_context_id'],
            candidate_id=status['candidate_id'],sources=sources,reviewer=reviewer,reviewed_at=now(),
            compiler_revision=NATIVE_CZ_REVISION,
            acceptance_report_sha256=hashlib.sha256((Path(workflow).parent/'acceptance-report.json').read_bytes()).hexdigest()),acceptance=result)
    write_json(Path(workflow).parent/'accepted-profile.json',profile)
    return profile


def validate_profile(root,profile,devices=None):
    """Revalidate a deployed profile before circuit use; enabled is a separate policy."""
    from .cz_workflow import load_workflow,workflow_status,fingerprint,_check_operating_point,_compensation_status
    import re
    if not isinstance(profile,dict) or profile.get('gate_verified') is not True:raise ValueError('independently accepted CZ profile required')
    provenance=profile.get('provenance',{});identifier=provenance.get('workflow_id','')
    if provenance.get('compiler_revision')!=NATIVE_CZ_REVISION:raise ValueError('CZ profile compiler revision differs from current native contract')
    if not isinstance(identifier,str) or not re.fullmatch(r'cz-[0-9a-f]{12}',identifier):raise ValueError('CZ profile lacks native workflow provenance')
    workflow=Path(root)/'data/cz-workflows'/identifier/'workflow.json'
    state=load_workflow(root,workflow);status=workflow_status(root,workflow)
    if status['missing_prerequisites'] or _compensation_status(root,state)!='current':raise ValueError('CZ profile prerequisites/phase evidence changed')
    if provenance.get('workflow_context_id')!=status['workflow_context_id'] or provenance.get('candidate_id')!=status['candidate_id']:
        raise ValueError('CZ profile context/candidate is stale')
    stored=read_json(workflow.parent/'accepted-profile.json')
    for key in ('pulse','gate_verified','provenance','acceptance'):
        if fingerprint(stored.get(key))!=fingerprint(profile.get(key)):raise ValueError('deployed CZ profile differs from experimenter acceptance')
    report_path=workflow.parent/'acceptance-report.json'
    if hashlib.sha256(report_path.read_bytes()).hexdigest()!=provenance.get('acceptance_report_sha256'):
        raise ValueError('CZ acceptance report changed; review again')
    if not profile.get('acceptance',{}).get('passed'):raise ValueError('CZ acceptance did not pass')
    for source in provenance.get('sources',[]):
        directory=Path(source['session']).resolve()
        if not directory.is_relative_to((Path(root)/'data/gate-calibrations').resolve()):raise ValueError('invalid acceptance source')
        for relative,digest in source['checksums'].items():
            path=(directory/relative).resolve()
            if not path.is_relative_to(directory) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('CZ acceptance source changed')
    if not provenance.get('sources'):raise ValueError('missing independent acceptance sources')
    if devices is not None:_check_operating_point(state['context'],devices,state['qubits'])
    return dict(valid=True,workflow_id=identifier,acceptance_scope=profile['acceptance']['acceptance_scope'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--workflow',type=Path,required=True);p.add_argument('--sessions',nargs='+',type=Path,required=True)
    p.add_argument('--criteria',type=Path,required=True);p.add_argument('--reviewer',required=True)
    a=p.parse_args(argv)
    print(json.dumps(qualify(a.root,a.workflow,a.sessions,read_json(a.criteria),a.reviewer),ensure_ascii=False,indent=2));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc:raise SystemExit(str(exc))
