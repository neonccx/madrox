"""Durable single entry to an explicitly frozen spectroscopy window."""
from pathlib import Path
import json
import os


def start_window_once(agent, batch, action):
    batch = Path(batch)
    session = Path(agent.current())
    if action['entry_tool'] != 'sq.spectroscopy':
        raise ValueError('Only the declared spectroscopy window may start')
    scan = action['entry_scan']
    if set(scan) != {'frequency_center_hz', 'frequency_span_hz', 'frequency_points'}:
        raise ValueError('Exact source-bound frequency scan required')
    if scan['frequency_span_hz'] != 1e9 or scan['frequency_points'] != 201:
        raise ValueError('Single 1GHz/201-frequency window required')
    marker = batch/'window-entries'/(action['qubit']+'.json')
    identity = dict(batch=str(batch), session=str(session), qubit=action['qubit'],
                    tool=action['entry_tool'], scan=scan)
    if marker.exists():
        if agent.p.read(marker)['identity'] != identity:
            raise ValueError('Window entry identity changed; never resubmit')
        for item in agent.p.state(session)['attempts']:
            obs = agent.p.read(session/item['path']/'observation.json')
            coverage = obs.get('acquisition_coverage', {})
            if (obs.get('tool') == 'sq.spectroscopy'
                    and obs.get('provenance', {}).get('parallel_campaign') == str(batch)
                    and coverage.get('complete') is True
                    and coverage.get('saved_points') == coverage.get('expected_points') == 203):
                return
        raise ValueError('Window already claimed without complete saved observation; preserve, never resubmit')
    if any(a['status'] == 'pending_review' for a in agent.p.state(session)['attempts']):
        raise ValueError('Review saved data before starting a new window')
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open('x', encoding='utf8') as stream:
        json.dump(dict(identity=identity, at=agent.p.now()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    agent._window_entry_submitting = True
    try:
        agent.run(action['entry_tool'], scan)
    finally:
        agent._window_entry_submitting = False
