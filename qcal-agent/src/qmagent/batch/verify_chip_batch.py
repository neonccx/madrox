"""Audit immutable saved points and OpenAI session exports, without hardware/API."""
from qcal_control.paths import project_file
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'qcal-agent/src'),str(ROOT/'qcal-training')]
from qmagent import lab_pipeline as p
from finetune.dataset import read_record,session_training_example
from qmagent.batch.run_chip_batch import session_entries
from qmagent.training_projection import training_path
from qmagent.local_training_export import session_records

def main():
    batch=Path(p.read(project_file(ROOT/'current_batch.json'))['batch']);manifest=p.read(batch/'batch.json')
    report=dict(batch=str(batch),audited_at=p.now(),batch_status=manifest['status'],
        raw_points_verified=0,model_decisions_verified=0,qubits=[],errors=[],
        human_reviewed=False,note='Snapshot audit; if running, later data are not covered by this audit.')
    for entry in session_entries(manifest):
        row=dict(qubit=entry['qubit'],status=entry['status'],raw_points=0,model_decisions=0,
                 incomplete_unlabelled_attempts=[],accepted_parameters={})
        if 'session' not in entry:report['qubits'].append(row);continue
        session=Path(entry['session']);state=p.state(session)
        for run in sorted((session/'acquisitions').glob('*')):
            for record in sorted(run.glob('*.point.json')):
                info=p.read(record);raw=run/info['raw_file']
                if hashlib.sha256(raw.read_bytes()).hexdigest()!=info['raw_file_sha256']:
                    report['errors'].append('Raw checksum mismatch: '+str(raw))
                else:row['raw_points']+=1
        records=session_records(session)
        row['model_decisions']=len(records)
        if records:
            expected=session_training_example(records)
            train=training_path(ROOT/'training_data'/session.name)
            actual=[json.loads(line) for line in train.read_text(encoding='utf-8').splitlines() if line.strip()]
            if actual!=[expected]:report['errors'].append('Session export mismatch: '+str(train))
            if sum(m['role']=='system' for m in expected['messages'])!=1:
                report['errors'].append('Expected one system message: '+str(train))
            row['training_file']=str(train)
        row['attempts']=len(state['attempts'])
        row['incomplete_unlabelled_attempts']=[a['index'] for a in state['attempts'] if a['status']=='interrupted_unlabelled']
        for step in state['completed_steps']:row['accepted_parameters'].update(step['calibrated_parameters'])
        row['parameters_are_final_certified']=False
        row['session']=str(session)
        report['raw_points_verified']+=row['raw_points'];report['model_decisions_verified']+=row['model_decisions']
        report['qubits'].append(row)
    destination=ROOT/'reports/verification'/batch.name;destination.mkdir(parents=True,exist_ok=True)
    name='audit-'+p.datetime.now(p.TZ).strftime('%Y%m%dT%H%M%S')
    p.save(destination/(name+'.json'),report)
    print(json.dumps(dict(report=str(destination/(name+'.json')),batch_status=report['batch_status'],
        raw_points_verified=report['raw_points_verified'],model_decisions_verified=report['model_decisions_verified'],
        errors=report['errors']),ensure_ascii=False))
    if report['errors']:raise SystemExit(1)

if __name__=='__main__':main()
