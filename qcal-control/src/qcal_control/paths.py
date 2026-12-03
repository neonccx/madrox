"""One canonical location per mutable config/pointer; old test roots still work."""
from pathlib import Path

FILES={
 'lab_config.json':'configs/lab_config.json',
 'local_agent.json':'configs/local_agent.json',
 'current_batch.json':'runtime/current_batch.json',
 'current_session.json':'runtime/current_session.json',
 'current_manual_session.json':'runtime/current_manual_session.json',
 'manual_display_sessions.json':'runtime/manual_display_sessions.json',
 'active_fresh_batch.json':'runtime/active_fresh_batch.json',
}


def project_file(path):
    path=Path(path)
    relative=FILES.get(path.name)
    if relative is None:return path
    candidate=path.parent/relative
    if candidate.is_file():return candidate
    if path.exists():return path
    if (path.parent/'configs/lq-interface.json').is_file():return candidate
    return path
