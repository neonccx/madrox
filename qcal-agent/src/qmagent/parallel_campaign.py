"""Offline preparation for independent qubit controllers; no hardware or model submission.

Only the coordinator publishes the returned campaign manifest. Workers own their
sessions and receipts; they must not rewrite shared current-session pointers.
Readout ownership does not imply isolation of shared XY sources or Z DAC boards.
"""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path


SELECTED_QUBITS = frozenset(
    f'q{row}_{column}'
    for row in (1, 3, 5, 7, 9, 11)
    for column in (1, 3, 5, 7, 9, 11)
    if (row, column) not in {(9, 7), (11, 7), (11, 9)}
)


def group_readout_routes(targets, snapshot_by_qubit):
    """Return ADC -> ordered qubits, requiring exact selected33 ownership.

    ADC channels after the board identifier are intentionally not route keys.
    Every target must occur exactly once in both the input and its snapshot.
    """
    targets = list(targets)
    if len(targets) != 33 or len(set(targets)) != 33 or set(targets) != SELECTED_QUBITS:
        raise ValueError('Targets must contain exactly the selected 33 distinct qubits')
    if set(snapshot_by_qubit) != set(targets):
        raise ValueError('Snapshot coverage must exactly match the selected targets')
    routes = {}
    for qubit in targets:
        snapshot = snapshot_by_qubit[qubit]
        devices = [device for device in snapshot.get('registry_snapshot', [])
                   if device.get('__name__') == qubit]
        if len(devices) != 1:
            raise ValueError('Snapshot requires exactly one target device: ' + qubit)
        readout = devices[0].get('channels', {}).get('readout')
        if (not isinstance(readout, (list, tuple)) or not readout
                or not isinstance(readout[0], str) or not readout[0].strip()
                or not readout[0].startswith('ADC')):
            raise ValueError('Snapshot requires a readout ADC board: ' + qubit)
        routes.setdefault(readout[0], []).append(qubit)
    if len(routes) != 4:
        raise ValueError('Selected targets must cover exactly four readout ADC routes')
    return dict(sorted(routes.items()))


def select_complete_routes(full_routes, selected_routes):
    """Select whole ADC owners from the already verified full route catalog."""
    if (not isinstance(selected_routes,(list,tuple)) or not selected_routes
            or not all(isinstance(r,str) for r in selected_routes)
            or len(set(selected_routes))!=len(selected_routes)
            or not set(selected_routes)<=set(full_routes)):
        raise ValueError('Requested routes must be distinct known ADC owners')
    return {adc:qubits for adc,qubits in full_routes.items() if adc in selected_routes}


def select_qubit_targets(full_routes, selected_qubits):
    """Select explicit known qubits without changing the full hardware catalog."""
    known={q for qubits in full_routes.values() for q in qubits}
    if (not isinstance(selected_qubits,(list,tuple)) or not selected_qubits
            or not all(isinstance(q,str) for q in selected_qubits)
            or len(set(selected_qubits))!=len(selected_qubits)
            or not set(selected_qubits)<=known):
        raise ValueError('Requested qubit targets must be distinct known qubits')
    selected=set(selected_qubits)
    return {adc:[q for q in qubits if q in selected]
            for adc,qubits in full_routes.items() if selected.intersection(qubits)}


def prepare_sessions(root, batch_dir, stamp, seed_snapshots, configs, origins, *, selected_routes=None,
                     selected_qubits=None, worker_unit='qubit'):
    """Create fresh independent SQ sessions from caller-selected saved inputs.

    Inputs are mappings keyed by the exact selected33 qubits. This helper never
    queries Registry, selects a newer seed, or writes global config/pointers.
    Existing paths are refused. Its only shared output is batch_dir/batch.json,
    published by this coordinator after all per-qubit sessions are prepared.
    """
    if worker_unit not in {'qubit', 'route'}:
        raise ValueError('worker_unit must be qubit or route')
    if selected_routes is not None and selected_qubits is not None:
        raise ValueError('Choose one route or qubit target selection scope')
    root = Path(root).resolve()
    data = (root / 'data').resolve()
    batch_dir = Path(batch_dir).resolve()
    if data.parent != root or batch_dir.parent != data:
        raise ValueError('The batch must be a direct child of root/data')
    if not isinstance(stamp, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', stamp):
        raise ValueError('Unsafe campaign stamp')
    targets = list(seed_snapshots)
    full_routes = group_readout_routes(targets, seed_snapshots)
    if set(configs) != set(targets) or set(origins) != set(targets):
        raise ValueError('Config and origin coverage must match every target')
    routes = full_routes if selected_routes is None else select_complete_routes(full_routes,selected_routes)
    if selected_qubits is not None:
        routes=select_qubit_targets(full_routes,selected_qubits)
    selected={qubit for qubits in routes.values() for qubit in qubits}
    targets=[qubit for qubit in targets if qubit in selected]
    sessions = {}
    for qubit in targets:
        config = configs[qubit]
        if config.get('qubit_id') != qubit or config.get('device_id') != 'N36C10':
            raise ValueError('Mismatched config identity for ' + qubit)
        if config.get('backend') != 'local_lqcs':
            raise ValueError('Campaign config must use local_lqcs: ' + qubit)
        if not isinstance(origins[qubit], dict):
            raise ValueError('Each origin must be a provenance mapping: ' + qubit)
        session = (data / f'N36C10-{qubit}-parallel-{stamp}').resolve()
        if session.parent != data or session.exists():
            raise ValueError('Session path escapes data or already exists: ' + str(session))
        sessions[qubit] = session
    if batch_dir.exists():
        raise ValueError('Campaign batch already exists: ' + str(batch_dir))
    skill = root / 'qcal-agent/skills/calibration-provisional-retry/SKILL.md'
    if not skill.is_file():
        raise ValueError('Local calibration skill is required before preparing sessions')

    from . import lab_pipeline as p
    from .stage_skills import pin_skills

    route_by_qubit = {qubit: adc for adc, qubits in routes.items() for qubit in qubits}
    created_at = p.now()
    skill_sha256 = hashlib.sha256(skill.read_bytes()).hexdigest()
    batch_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for qubit, session in sessions.items():
        session.mkdir(exist_ok=False)
        state = p.state(session)
        state['identity'] = ['N36C10', qubit, session.name]
        p.save(session / 'session.json', state)
        p.save(session / 'hardware_snapshot.json', copy.deepcopy(seed_snapshots[qubit]))
        p.save(session / 'agent_config.json', copy.deepcopy(configs[qubit]))
        pin_skills(root, session)
        origin = copy.deepcopy(origins[qubit])
        origin.update(created_at=created_at, batch=str(batch_dir),
            previous_data_preserved=True, new_independent_measurements=True,
            backend='local_lqcs', synthetic=False, skill_sha256=skill_sha256,
            all_stages_require_new_measurements=True, all_stages_require_new_measurement=True,
            route=route_by_qubit[qubit])
        p.save(session / 'session_origin.json', origin)
        entries.append(dict(qubit=qubit, session=str(session), status='prepared',
                            route=route_by_qubit[qubit]))
    assignments = {q: [q] for q in targets} if worker_unit == 'qubit' else copy.deepcopy(routes)
    manifest = dict(schema_version='single-qubit-parallel-v1', batch=str(batch_dir),
        created_at=created_at, status='prepared', target_count=len(targets),
        worker_count=len(assignments), worker_unit=worker_unit,
        agent_assignments=assignments, max_parallel_width=len(assignments),
        target_wall_seconds=1800,physical_quality_verified=False,
        routes=routes, qubits=entries, workflow_version=state['route']['workflow_version'],
        hardware_acquisition_submitted=False, review_source='model', human_reviewed=False,
        previous_data_preserved=True, all_stages_require_new_measurements=True)
    if selected_routes is not None:
        manifest['route_selection']=dict(full_routes=copy.deepcopy(full_routes),
                                         requested_adcs=list(selected_routes))
    if selected_qubits is not None:
        manifest['target_selection']=dict(full_routes=copy.deepcopy(full_routes),
                                          requested_qubits=list(selected_qubits))
    models = {origin.get('model') for origin in origins.values()}
    if len(models) == 1 and None not in models:
        manifest['model'] = next(iter(models))
    p.save(batch_dir / 'batch.json', manifest)
    return manifest
