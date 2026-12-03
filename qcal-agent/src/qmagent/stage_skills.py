"""Select and pin stage-specific local calibration instructions."""
import hashlib
import json
from pathlib import Path

SKILL_DIR = Path('qcal-agent/skills/calibration-provisional-retry')


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _bundle_digest(files):
    return _digest(json.dumps(files, sort_keys=True, separators=(',', ':')).encode())


def _relative(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Skill path escapes bundle')
    return path


def verify_pinned_skills(session):
    session = Path(session)
    receipt = session / 'session_skill_manifest.json'
    if not receipt.is_file():
        return None  # Historical sessions keep their original monolithic prompt.
    data = json.loads(receipt.read_text(encoding='utf-8'))
    if data.get('version') != 'qcal-stage-skills-v1':
        raise ValueError('Unknown pinned skill bundle version')
    if _bundle_digest(data['files']) != data['bundle_sha256']:
        raise ValueError('Pinned skill manifest checksum changed')
    for name, expected in data['files'].items():
        path = _relative(session / 'session_skills', name)
        if not path.is_file() or _digest(path.read_bytes()) != expected:
            raise ValueError('Pinned skill file changed: ' + name)
    if _digest((session / 'session_skill.md').read_bytes()) != data['files']['SKILL.md']:
        raise ValueError('Pinned global skill compatibility copy changed')
    return data


def pin_skills(root, session, *, replace=False):
    root, session = Path(root), Path(session)
    source = root / SKILL_DIR
    manifest = source / 'skill_manifest.json'
    if not manifest.is_file():
        if (source / 'SKILL.md').is_file():
            (session / 'session_skill.md').write_bytes((source / 'SKILL.md').read_bytes())
        return None
    if not replace and ((session / 'session_skill.md').exists() or (session / 'session_skills').exists()):
        raise ValueError('Do not repin an existing session')
    index = json.loads(manifest.read_text(encoding='utf-8'))
    names = ['SKILL.md', 'skill_manifest.json', *index['stages'].values(),
             *index['extensions'].values(), *index['recovery'].values(), *index.get('resources', [])]
    files = {}
    for name in dict.fromkeys(names):
        content = _relative(source, name).read_bytes()
        target = _relative(session / 'session_skills', name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        files[name] = _digest(content)
    (session / 'session_skill.md').write_bytes((source / 'SKILL.md').read_bytes())
    result = dict(version='qcal-stage-skills-v1', files=files,
                  bundle_sha256=_bundle_digest(files))
    (session / 'session_skill_manifest.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    verify_pinned_skills(session)
    return result


def select_skills(root, session=None, *, stage_id=None, analysis=None, state=None, extension=None):
    root = Path(root)
    session = Path(session) if session is not None else None
    receipt = verify_pinned_skills(session) if session is not None else None
    if session is not None and receipt is None and (session / 'session_skill.md').is_file():
        text = (session / 'session_skill.md').read_text(encoding='utf-8')
        return dict(text=text, version='legacy-pinned', files=['session_skill.md'],
                    characters=len(text), sha256=_digest(text.encode()))
    directory = session / 'session_skills' if receipt else root / SKILL_DIR
    manifest = directory / 'skill_manifest.json'
    if not manifest.is_file():
        path = directory / 'SKILL.md'
        text = path.read_text(encoding='utf-8') if path.is_file() else ''
        return dict(text=text, version='legacy', files=['SKILL.md'] if text else [],
                    characters=len(text), sha256=_digest(text.encode()))
    index = json.loads(manifest.read_text(encoding='utf-8'))
    files = ['SKILL.md']
    if extension:
        if extension not in index['extensions']:
            raise ValueError('No skill for extension: ' + extension)
        files.append(index['extensions'][extension])
    elif stage_id:
        if stage_id not in index['stages']:
            raise ValueError('No skill for calibration stage: ' + stage_id)
        files.append(index['stages'][stage_id])
    analysis = analysis or {}
    failed_history = any(s.get('calibration_success') is False
                         for s in (state or {}).get('completed_steps', [])[-3:])
    acceptance = analysis.get('acceptance', {})
    iq_failure = stage_id in {'iq_initial', 'iq_validation'} and (
        acceptance.get('passed') is False or acceptance.get('automatic_gate_passed') is False
        or analysis.get('working_decision', {}).get('status') in {'failed', 'unavailable'}
        or failed_history)
    if stage_id in {'bias_map', 'drive_search'} and (
            analysis.get('bias_response_summary', {}).get('reconsider_fread')
            or analysis.get('response_detected') is False or failed_history):
        files.append(index['recovery']['readout_branch'])
    from .calibration_progress import visible_iq
    if stage_id in {'iq_initial','iq_validation'} and (analysis.get('initial_optimization',{}).get('permitted') or visible_iq(analysis)):
        iq_failure=False  # Final acceptance failure must not load preparation recovery for usable initial IQ.
    if iq_failure:
        files.extend([index['recovery']['preparation'], index['recovery']['readout_branch']])
    text = '\n\n'.join(_relative(directory, f).read_text(encoding='utf-8').strip()
                       for f in dict.fromkeys(files))
    return dict(text=text, version=index['version'], files=list(dict.fromkeys(files)),
                stage_id=stage_id, extension=extension, characters=len(text),
                sha256=_digest(text.encode()), bundle_sha256=receipt['bundle_sha256'] if receipt else None)
