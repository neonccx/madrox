"""Continue a completely known saved acquisition prefix; never replay raw points.

Caller owns the sole project broker and a new intent after the prior owner exited.
Every prefix task/result and raw checksum must agree before any new request.
"""
from copy import deepcopy
from concurrent.futures import Future
from pathlib import Path
import hashlib
import numpy as np
from . import lab_pipeline as p
from .storage import SessionLock
from .parallel_acquisition import PointRequest


def verified_prefix(run,plan,shots):
    run=Path(run);raws=sorted(run.glob('[0-9][0-9][0-9][0-9][0-9].npz'))
    indices=[int(f.stem) for f in raws]
    if indices!=list(range(len(indices))) or len(indices)>len(plan['points']):raise ValueError('Saved prefix is not contiguous')
    records=[]
    for index,raw in enumerate(raws):
        meta=p.read(run/f'{index:05d}.point.json');point=plan['points'][index]
        if (meta.get('index')!=index or meta.get('role')!=point['role'] or meta.get('coordinates')!=point['coordinates']
                or meta.get('shots')!=shots or meta.get('parallel_qubit')!=plan['qubit']
                or hashlib.sha256(raw.read_bytes()).hexdigest()!=meta.get('raw_file_sha256')):
            raise ValueError('Saved prefix point identity/checksum differs')
        tx=Path(meta['parallel_transaction']);result=p.read(tx/'result.json');request=p.read(tx/'request.json')
        match=[m for m in result.get('members',[]) if m.get('qubit')==plan['qubit'] and Path(m['run']).resolve()==run.resolve() and m.get('index')==index]
        requested=[m for m in request.get('members',[]) if m.get('qubit')==plan['qubit'] and Path(m['run']).resolve()==run.resolve() and m.get('index')==index]
        if (result.get('all_members_raw_saved') is not True or result.get('native_task_id')!=meta.get('native_task_id')
                or len(match)!=1 or match[0].get('raw_sha256')!=meta['raw_file_sha256']
                or len(requested)!=1 or requested[0].get('point_sha256')!=p.sha256_json(point)):
            raise ValueError('Saved prefix lacks exact returned/durable task evidence')
        with np.load(raw,allow_pickle=False) as archive:
            iq=archive['iq']
            if iq.shape!=(shots,1,2) or not np.isfinite(iq).all():raise ValueError('Malformed saved prefix IQ')
            records.append(dict(role=point['role'],coordinates=point['coordinates'],iq=iq.tolist()))
    return records


def complete_pending_prefix(agent,source_batch):
    directory=agent.current();broker=agent.p.broker;source_batch=Path(source_batch)
    status=p.read(source_batch/'parallel-hardware-status.json');failure=p.read(source_batch/'parallel-hardware-failure.json')
    if (not (source_batch/'STOP_REQUESTED').exists() or failure.get('error_type')!='InterruptedError'
            or status['native_tasks']!=status['returned_tasks']):
        raise ValueError('Continuation requires an ended saved-boundary stop, no uncertain task')
    with SessionLock(directory):
        state=p.state(directory);pending=[a for a in state['attempts'] if a['status']=='pending_review']
        if not pending:return None
        if len(pending)!=1:raise ValueError('One pending acquisition required')
        item=pending[0];partial=directory/item['path'];old=p.read(partial/'observation.json')
        if old.get('acquisition_coverage',{}).get('complete'):return None  # Decision only; never remeasure.
        candidates=[]
        for run in (directory/'acquisitions').iterdir():
            if not (run/'request.json').is_file():continue
            plan=p.read(run/'request.json')
            if p.sha256_json(plan)==old.get('provenance',{}).get('plan_sha256'):candidates.append((run,plan))
        if len(candidates)!=1:raise ValueError('Partial acquisition must map to exactly one saved plan')
        run,plan=candidates[0];shots=old['acquisition']['shots']
        if plan.get('route_sha256')!=p.sha256_json(state['route']):raise ValueError('Route changed since partial acquisition')
        records=verified_prefix(run,plan,shots);count=len(records)
        if old['cloud_points']!=records[:len(old['cloud_points'])]:raise ValueError('Partial observation differs from saved raw prefix')
        archive=run/'continuations'/p.sha256_json(old);archive.mkdir(parents=True,exist_ok=False)
        for name in ['observation.json','failure.json','progress.json']:
            source=run/name
            if source.exists():(archive/name).write_bytes(source.read_bytes())
        (archive/'session-before.json').write_bytes((directory/'session.json').read_bytes())
        observation=deepcopy(old);observation['cloud_points']=records
        observation['provenance']['saved_prefix_continuation']=dict(source_batch=str(source_batch),
            original_attempt=item['path'],original_observation_sha256=p.sha256_json(old),
            prefix_points=count,hardware_replayed=False,archive=str(archive))
        for index in range(count,len(plan['points'])):
            if (broker.batch/'STOP_REQUESTED').exists():raise InterruptedError('Continuation stopped at saved point')
            point=plan['points'][index]
            if (run/f'{index:05d}.npz').exists():raise ValueError('Never overwrite a saved hardware point')
            member=PointRequest(dict(qubit=plan['qubit'],point=point,registry_snapshot=plan['registry_snapshot']),run,index,shots,Future())
            iq=broker.submit(member,plan['wiring'])
            observation['cloud_points'].append(dict(role=point['role'],coordinates=point['coordinates'],iq=iq[:,-1:,:].tolist()))
            observation['acquisition_coverage'].update(saved_points=index+1)
            p.save(run/'progress.json',dict(updated_at=p.now(),**observation['acquisition_coverage']))
        observation['acquisition_coverage'].update(complete=True,saved_points=len(plan['points']))
        # Original partial attempt remains byte-for-byte archived; it never had
        # an accepted decision and is not exported as a separate training step.
        item.update(status='interrupted_partial',superseded_by_complete_continuation=True)
        p.save(directory/'session.json',state)
        p.save(run/'observation.json',observation);p.save(run/'progress.json',dict(updated_at=p.now(),**observation['acquisition_coverage']))
        p.save(archive/'completed.json',dict(prefix_points=count,new_points=len(plan['points'])-count,
            hardware_replayed=False,full_observation_sha256=p.sha256_json(observation)))
        return p.ingest(directory,observation)
