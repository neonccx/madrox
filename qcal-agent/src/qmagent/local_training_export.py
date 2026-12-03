"""Source-neutral complete-session exports, with truthful external provenance."""
from qcal_control.paths import project_file
import json
from pathlib import Path


def session_records(session):
    from finetune.dataset import read_record
    session=Path(session);state=json.loads((session/'session.json').read_text(encoding='utf-8'))
    return [read_record(session/item['record']) for item in state['attempts'] if item.get('record')]


def training_enabled(session):
    path=Path(session)/'agent_config.json'
    return not path.exists() or json.loads(path.read_text(encoding='utf-8-sig')).get('generate_training',True)


def export_saved_session(root,session,status='updated'):
    if not training_enabled(session):return None
    from finetune.dataset import session_training_example,label_provenance
    from .training_projection import write_export
    root,session=Path(root),Path(session);records=session_records(session)
    if not records:return None
    delivery_root=root/'qcal-agent' if session.resolve().is_relative_to((root/'qcal-agent'/'data').resolve()) else root
    target=delivery_root/'training_data'/session.name
    provenance=[label_provenance(record) for record in records]
    info=write_export(target,[session_training_example(records)],provenance,
        archive_root=root/'reports/history/backups/training-source-neutral-versions')
    manifest=dict(session=str(session),status=status,decision_count=len(records),
        target=records[0]['qubit_id'],sample_unit='session',records=provenance,**info)
    from qmagent import lab_pipeline as p
    p.save(target/'manifest.json',manifest)
    (target/'README.md').write_text('训练只读取manifest.json的training_file所指JSONL。来源只在文件名和provenance索引中；'
        'messages/tools不含标注来源。完整session保留此前失败及后续判断，不能按来源拆散同一session到不同数据划分。\n',encoding='utf-8')
    return manifest


def refresh_batch(root,session):
    root,session=Path(root),Path(session);pointer=project_file(root/'current_batch.json')
    if not pointer.exists():return
    batch=Path(json.loads(pointer.read_text(encoding='utf-8'))['batch'])
    manifest=json.loads((batch/'batch.json').read_text(encoding='utf-8'))
    if any(Path(entry.get('session','')).resolve()==session.resolve() for entry in manifest['qubits']):
        from qmagent.batch.run_chip_batch import export_batch
        export_batch(batch,manifest)


def export_model_session(agent,status='running'):
    # Compatibility API: export the whole trajectory, not just model rows.
    session=agent.current()
    if not training_enabled(session):return None
    records=session_records(session)
    from .settings import load_settings
    summary=dict(session=str(session),status=status,model=load_settings(agent.home).model,target=agent.config['qubit_id'],
        decision_count=len(records),workflow=agent.status()['workflow'],updated_at=agent.p.now(),
        label_sources=sorted({r['review_source'] for r in records}))
    agent.p.save(session/'model_run_summary.json',summary)
    return export_saved_session(agent.root,session,status)
