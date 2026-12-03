"""Export verified whole CZ trajectories with a separate positive-only dataset."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from datetime import datetime

from qcal_control import cz_dataset as dataset
from qcal_control.storage import read_json,write_json,now
from qmagent.cz_agent import working_quality,WORKING_TARGETS


def campaign_target(bodies,*,explicit_goal=None):
    if explicit_goal is not None:
        if type(explicit_goal) is not int or explicit_goal<=0:
            raise ValueError('positive explicit updated campaign goal required')
        return explicit_goal
    values=[body.get('campaign_target_count',body['target_count']) for body in bodies]
    if not values or any(type(v) is not int or v<=0 for v in values):
        raise ValueError('positive explicit campaign target required')
    return max(values)


def teacher_provenance(attempts,*,allow_interactive=False):
    sources=set();models=set();unknown=False
    for attempt in attempts:
        review=attempt['review'];source=review.get('review_source');sources.add(source)
        if source=='model':
            model=review.get('teacher_model')
            if model!='gpt-6.1-sol':raise ValueError('unexpected actual API model source in campaign')
            models.add(model)
        elif source=='assistant':
            if not allow_interactive:raise ValueError('interactive assistant provenance requires explicit opt-in')
            if 'generation' in review or 'teacher_model' in review:
                raise ValueError('interactive assistant cannot claim an API generation or model identity')
            receipt=review.get('assistant_receipt',{})
            if (receipt.get('origin')!='codex_interactive_assistant' or receipt.get('backend_model_id') is not None
                    or receipt.get('backend_model_id_exposed') is not False):
                raise ValueError('invalid interactive teacher identity')
            unknown=True
        else:raise ValueError('unsupported teacher source in automatic/interactive campaign')
    return dict(actual_models=sorted(models),guidance_sources=sorted(sources),backend_model_id_unexposed=unknown)


def campaign_progress(entries,goal,unit):
    if unit not in ('distinct_couplers','workflow_trajectories'):
        raise ValueError('unknown successful campaign goal unit')
    positive={e['round']:e for e in entries if e.get('positive')}
    couplers=sorted({e['coupler'] for e in positive.values()})
    count=len(positive) if unit=='workflow_trajectories' else len(couplers)
    return dict(successful_count=count,successful_couplers=couplers,
        successful_trajectory_count=len(positive),successful_coupler_count=len(couplers),
        goal_unit=unit,calibration_goal_met=count>=goal)


def campaign_rounds(bodies):
    """Include immutable failed rounds retained when a target is refined."""
    rounds={}
    def visit(target):
        for previous in target.get('previous_rounds',[]):
            if previous['coupler']!=target['coupler']:
                raise ValueError('previous round must belong to the same coupler')
            visit(previous)
        rounds[target['round']]=target
    for body in bodies:
        for target in body['targets']:visit(target)
    return rounds


def export_campaign(root,requests,destination,*,allow_interactive=False,successful_goal=None,goal_unit='distinct_couplers'):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if not destination.is_relative_to(root/'training_data/gate-calibrations'):
        raise ValueError('campaign export must stay inside gate-calibrations training data')
    if str(root/'qcal-training') not in sys.path:sys.path.insert(0,str(root/'qcal-training'))
    from finetune.dataset import validate_session_example
    paths=[Path(p).resolve() for p in requests];bodies=[read_json(p) for p in paths]
    goal=campaign_target(bodies,explicit_goal=successful_goal)
    rounds=campaign_rounds(bodies)
    targets=sorted({t['coupler'] for body in bodies for t in body['targets']})
    destination.mkdir(parents=True,exist_ok=True)
    positive=[];review=[];entries=[]
    for directory,target in rounds.items():
        folder=Path(directory);wf=folder/'workflow.json';result=folder/'results/result.json'
        if not result.exists():
            entries.append(dict(coupler=target['coupler'],round=str(folder),exported=False,status=target['status']))
            continue
        r=read_json(result);bundle=dataset.export_workflow(root,wf,assistant_final=True)
        validate_session_example(bundle['example']);dataset._verify_export(bundle)
        draft=dataset.draft(root,wf);quality=working_quality(draft['observations'])
        final=draft['attempts'][-1]['review'];decision=final['decision']
        success=bool(r['status']=='calibration_succeeded' and decision['next_action']=='finish'
            and decision['calibration_success'] and quality['passed'])
        teachers=teacher_provenance(draft['attempts'],allow_interactive=allow_interactive)
        line=json.dumps(bundle['example'],ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
        out=root/'training_data/gate-calibrations'/folder.name
        original=out/'training.model.jsonl'
        if original.exists() and r.get('training_sha256'):
            existing=original.read_bytes();normalized=original.read_text(encoding='utf8').encode('utf8')
            if (hashlib.sha256(existing).hexdigest()!=r['training_sha256']
                    and hashlib.sha256(normalized).hexdigest()==r['training_sha256']):
                # Reconcile Windows newline translation with the recorded UTF-8
                # payload hash; the JSON and source evidence are unchanged.
                original.write_bytes(normalized)
        if original.exists() and original.read_text(encoding='utf8')!=line:
            # The original export may be referenced by an immutable result/SHA.
            # Keep it; publish the privacy projection as an explicit new version.
            out=out/'public-summary-v2'
        out.mkdir(parents=True,exist_ok=True);write_json(out/'bundle.json',bundle)
        if not (out/'training.model.jsonl').exists() or (out/'training.model.jsonl').read_text(encoding='utf8')!=line:
            (out/'training.model.jsonl').write_bytes(line.encode('utf8'))
        write_json(out/'manifest.json',bundle['source_manifest'])
        (positive if success else review).append(line)
        starts=[]
        for attempt in draft['attempts']:
            session=Path(attempt['session']);receipt=session/'acquisitions/0000.native-task.json'
            stamp=read_json(receipt)['submitted_at'] if receipt.exists() else read_json(session/'run.json')['created_at']
            starts.append(datetime.fromisoformat(stamp))
        first=min(starts);finished=datetime.fromisoformat(r['finished_at'])
        entries.append(dict(coupler=target['coupler'],round=str(folder),workflow=str(wf),exported=True,
            status=r['status'],positive=success,**teachers,quality_checks=quality['checks'],
            measured_stages=len(draft['observations']),training_path=str(out/'training.model.jsonl'),
            raw_points=sum(o['completed_points'] for o in draft['observations']),
            first_native_submission_at=first.isoformat(),finished_at=finished.isoformat(),elapsed_seconds=(finished-first).total_seconds(),
            training_sha256=hashlib.sha256((out/'training.model.jsonl').read_bytes()).hexdigest()))
    outputs={}
    for name,lines in [('successful.model.jsonl',positive),('needs-review.model.jsonl',review)]:
        path=destination/name;path.write_bytes(''.join(lines).encode('utf-8'))
        for line in path.read_text(encoding='utf-8').splitlines():validate_session_example(json.loads(line))
        outputs[name]=dict(path=str(path),rows=len(lines),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    progress=campaign_progress(entries,goal,goal_unit)
    manifest=dict(schema_version='cz-campaign-training-v1',updated_at=now(),candidate_couplers=targets,
        candidate_coupler_count=len(targets),target_count=goal,**progress,
        actual_model=None if any(e.get('backend_model_id_unexposed') for e in entries) else 'gpt-6.1-sol',
        includes_interactive_guidance=any(e.get('backend_model_id_unexposed') for e in entries),
        raw_root=str(root/'data/gate-calibrations'),
        acceptance_criteria=dict(WORKING_TARGETS),
        requests=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        outputs=outputs,rounds=entries,validation='JSON + validate_session_example + CZ bundle/source SHA + recomputed working quality',
        scope='Positive set requires measured working quality; review trajectories are separate, never relabelled as successful gates.')
    write_json(destination/'campaign-manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('D:/bishe'))
    p.add_argument('--requests',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();m=export_campaign(a.root,a.requests,a.out)
    print(json.dumps({k:m[k] for k in ('successful_count','target_count','calibration_goal_met','outputs')},ensure_ascii=False))


if __name__=='__main__':main()
