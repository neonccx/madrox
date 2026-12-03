"""Bounded serial calibration of an explicit, durable user-selected qubit batch."""
from qcal_control.paths import project_file
import argparse,copy,hashlib,json,sys,traceback,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'qcal-agent/src'),str(ROOT/'qcal-training')]
from qmagent import lab_pipeline as p
from qmagent.execution_status import MINIMUM_SUCCESS_ATTEMPTS,target_execution_status
from qmagent.local_lab import LocalLabAgent
from qmagent.storage import SessionLock


def session_entries(manifest):
    for entry in manifest['qubits']:
        for previous in entry.get('previous_sessions',[]):
            yield dict(qubit=entry['qubit'],**previous)
        yield entry


def preflight(batch, manifest):
    from qcal_control.legacy_plan import compile_point
    previews=[]
    for entry in manifest['qubits']:
        if entry['status']!='prepared':continue
        session=Path(entry['session']);snapshot=p.read(session/'hardware_snapshot.json')
        config=p.read(session/'agent_config.json')
        agent=object.__new__(LocalLabAgent);agent.config=config
        q=next(q for q in snapshot['registry_snapshot'] if q['__name__']==entry['qubit'])
        try:
            tools={}
            for tool,scan in config['default_scans'].items():
                points=agent.check_plan(tool,scan,q)
                for index in sorted({0,len(points)//2,len(points)-1}):
                    compile_point(points[index],copy.deepcopy(snapshot['registry_snapshot']),entry['qubit'],snapshot['wiring'])
                tools[tool]=len(points)
            preview=dict(qubit=entry['qubit'],status='passed',points=tools)
        except Exception as exc:
            entry.update(status='preflight_failed',reason=type(exc).__name__+': '+str(exc))
            preview=dict(qubit=entry['qubit'],status='failed',reason=entry['reason'])
        previews.append(preview)
        print('PREFLIGHT',json.dumps(preview),flush=True)
    p.save(batch/'preflight.json',dict(created_at=p.now(),qubits=previews,hardware_submitted=False))
    p.save(batch/'batch.json',manifest)


def export_batch(batch,manifest):
    """One OpenAI multi-turn example per qubit session; never mix identities."""
    from finetune.dataset import read_record,session_training_example
    from qmagent.local_training_export import session_records
    from qmagent.training_projection import write_export
    target=ROOT/'training_data'/batch.name;target.mkdir(parents=True,exist_ok=True)
    lines=[];sources=[];provenance=[]
    for entry in session_entries(manifest):
        if 'session' not in entry:continue
        session=Path(entry['session'])
        records=session_records(session)
        if not records:continue
        example=session_training_example(records)
        lines.append(json.dumps(example,ensure_ascii=False,allow_nan=False))
        sources.append(dict(qubit=entry['qubit'],session=str(session),decisions=len(records),
                            status=entry['status'],human_reviewed=all(r['review_source']=='human' for r in records),
                            label_sources=sorted({r['review_source'] for r in records})))
        provenance.extend(dict(record_id=r['record_id'],session_id=r['session_id'],review_source=r['review_source'],teacher_model=r.get('teacher_model')) for r in records)
    info=write_export(target,[json.loads(line) for line in lines],provenance,archive_root=ROOT/'reports/history/backups/training-source-neutral-versions')
    p.save(target/'manifest.json',dict(batch=str(batch),updated_at=p.now(),status=manifest['status'],
        target_count=manifest['target_count'],session_count=len(lines),sample_unit='qubit_session',
        sha256=info['training_file_sha256'],sources=sources,**info,
        note='Failures/retests preserved; workflow coverage is not physical certification.'))
    print('TRAINING_CHECKPOINT',target/info['training_file'],'sessions='+str(len(lines)),flush=True)


def execute_with_model_recovery(agent,terminal,batch,manifest,entry,*,recovery_seconds=3600):
    """Recover only the saved decision in this authorized batch process.

    This is not a scheduler or a hardware retry. LocalLabAgent.auto consumes a
    pending review before it is allowed to submit the next physical experiment.
    """
    from qmagent.api_policy import is_model_transport_error
    first_failure=None;failures=0
    while True:
        if (batch/'STOP_REQUESTED').exists():raise KeyboardInterrupt('Batch stop requested')
        try:
            terminal.execute(continuous=True,limit=agent.config['max_experiments'],authorized=True)
            entry.pop('reason',None)
            manifest.update(status='running');entry.update(status='running')
            p.save(batch/'batch.json',manifest)
            return
        except Exception as exc:
            if not is_model_transport_error(exc):raise
            # A missing response is not permission to remeasure. Pending data
            # and completed task receipts must exist before recovery is allowed.
            session=agent.current();p.require_no_uncertain_tasks(session)
            if not agent.status()['pending']:raise RuntimeError('Model recovery requires saved pending measurement') from exc
            now=time.monotonic()
            if first_failure is None:first_failure=now
            failures+=1
            if now-first_failure>=recovery_seconds:raise
            delay=min(60,5*2**min(failures-1,4),recovery_seconds-(now-first_failure))
            entry.update(status='waiting_model',reason='Gateway connection lost; this batch process is retrying saved decision only')
            manifest.update(status='waiting_model')
            receipt=dict(at=p.now(),retry=failures,delay_seconds=delay,error_type=type(exc).__name__,
                hardware_resubmitted=False,saved_measurement_reused=True)
            p.save(session/'model_connection_recovery.json',receipt)
            p.event(session,'model_connection_recovery',**receipt)
            p.save(batch/'batch.json',manifest)
            print('MODEL_CONNECTION_RECOVERY',entry['qubit'],json.dumps(receipt),flush=True)
            # Respond to a stop request while backing off. Never spin or
            # create a second driver, timer, scheduled job or hardware task.
            remaining=delay
            while remaining>0:
                if (batch/'STOP_REQUESTED').exists():raise KeyboardInterrupt('Batch stop requested')
                step=min(5,remaining);time.sleep(step);remaining-=step
            manifest.update(status='running');entry.update(status='running')
            p.save(batch/'batch.json',manifest)


def run(batch,manifest):
    from qmagent.local_terminal import LocalTerminal
    from qmagent.api_policy import is_model_transport_error
    class BatchAgent(LocalLabAgent):
        def run(self,tool,scan=None):
            if (batch/'STOP_REQUESTED').exists():raise KeyboardInterrupt('Batch stop requested')
            session=self.current()
            expected=p.read(session/'session_origin.json')['skill_sha256']
            pinned=session/'session_skill.md'
            skill=pinned if pinned.is_file() else ROOT/'qcal-agent/skills/calibration-provisional-retry/SKILL.md'
            from qmagent.stage_skills import verify_pinned_skills
            verify_pinned_skills(session)
            if hashlib.sha256(skill.read_bytes()).hexdigest()!=expected:
                raise RuntimeError('Skill changed during batch; stop to preserve session prompt consistency')
            print('ACQUIRE',self.config['qubit_id'],tool,json.dumps(scan,ensure_ascii=False),flush=True)
            return super().run(tool,scan)
    if manifest['status'] not in {'prepared','preflight_complete','recovery_verified','waiting_model'}:
        raise ValueError('Batch already started; inspect saved progress before resuming, never launch duplicate acquisitions')
    manifest.update(status='running',started_at=p.now(),hardware_acquisition_submitted=False)
    p.save(batch/'batch.json',manifest)
    try:
        with SessionLock(batch):
            for entry in manifest['qubits']:
                if entry['status'] not in {'prepared','recovery_verified','waiting_model'}:continue
                if (batch/'STOP_REQUESTED').exists():raise KeyboardInterrupt('Batch stop requested')
                session=Path(entry['session'])
                # Cross-qubit switch is serialized and preserves independent seed settings.
                with SessionLock(ROOT):
                    p.save(project_file(ROOT/'current_session.json'),dict(session=str(session)))
                    p.save(project_file(ROOT/'local_agent.json'),p.read(session/'agent_config.json'))
                    lab=p.read(project_file(ROOT/'lab_config.json'));lab['qubit_id']=entry['qubit'];p.save(project_file(ROOT/'lab_config.json'),lab)
                agent=BatchAgent(ROOT)
                for previous in session_entries(manifest):
                    if 'session' in previous:p.require_no_uncertain_tasks(Path(previous['session']))
                entry.update(status='running',started_at=p.now())
                manifest['active_qubit']=entry['qubit'];p.save(batch/'batch.json',manifest)
                print('\nBATCH_TARGET',entry['qubit'],'DATA',session,flush=True)
                try:
                    terminal=LocalTerminal(agent)
                    terminal.banner()
                    manifest['hardware_acquisition_submitted']=True
                    p.save(batch/'batch.json',manifest)
                    execute_with_model_recovery(agent,terminal,batch,manifest,entry)
                    status=agent.status()
                    terminal_status,attempts=target_execution_status(status)
                    entry.update(status=terminal_status,workflow=status['workflow'],attempts=attempts,
                                 minimum_success_attempts=MINIMUM_SUCCESS_ATTEMPTS,
                                 success_gate_passed=terminal_status=='workflow_executed',finished_at=p.now())
                except KeyboardInterrupt:
                    entry.update(status='stopped',finished_at=p.now());raise
                except Exception as exc:
                    p.save(session/'batch_error.json',dict(time=p.now(),type=type(exc).__name__,
                        message=str(exc) if isinstance(exc,ValueError) else 'Local diagnostics retained; no blind hardware retry'))
                    entry.update(status='needs_review',error_type=type(exc).__name__,finished_at=p.now())
                    # Only a cleanly saved, completed acquisition permits moving on.
                    p.require_no_uncertain_tasks(session)
                    if is_model_transport_error(exc):
                        entry.update(status='waiting_model',reason='Model connection failed; measurement saved, calibration decision pending')
                        raise
                    if not isinstance(exc,ValueError):raise
                    print('TARGET_NEEDS_REVIEW',entry['qubit'],str(exc),flush=True)
                p.save(batch/'batch.json',manifest)
                export_batch(batch,manifest)
            manifest['status']='batch_attempted'
            manifest['active_qubit']=None
    except BaseException as exc:
        manifest.update(status=('stopped' if isinstance(exc,KeyboardInterrupt) else 'waiting_model' if is_model_transport_error(exc) else 'blocked'),
                        error_type=type(exc).__name__)
        print('BATCH_STOPPED',manifest['status'],type(exc).__name__,flush=True)
        raise
    finally:
        manifest['updated_at']=p.now();p.save(batch/'batch.json',manifest)
        export_batch(batch,manifest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    batch=Path(p.read(project_file(ROOT/'current_batch.json'))['batch']);manifest=p.read(batch/'batch.json')
    if args.preflight:preflight(batch,manifest)
    if args.run:run(batch,manifest)

if __name__=='__main__':main()
