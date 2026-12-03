"""Evidence gates for one prospective change of the saved readout context."""
from math import isclose


def _matches(left, right, keys):
    return all(key in left and key in right and isclose(left[key], right[key], rel_tol=0.,
        abs_tol=1e-12 if key == 'z_bias' else 1e-4) for key in keys)


def validate_new_readout(old, proposed, supported_points, current):
    keys = ('readout_frequency_hz', 'z_bias')
    if set(proposed) != set(keys) or _matches(old, proposed, keys):
        raise ValueError('Exactly one changed readout pair required')
    if not any(_matches(proposed, point, keys) for point in supported_points):
        raise ValueError('Readout pair lacks saved supported branch evidence')
    if not _matches(proposed, current, keys):
        raise ValueError('Current seed differs from the saved readout pair')
    return dict(proposed)


def require_current_iq(rows, current, batch):
    keys = ('readout_frequency_hz', 'z_bias', 'drive_frequency_hz')
    for row in reversed(rows):
        obs = row['observation']
        coverage = obs.get('acquisition_coverage', {})
        provenance = obs.get('provenance', {})
        if (obs.get('tool') == 'sq.iqraw' and provenance.get('parallel_campaign') == str(batch)
                and coverage.get('complete') is True
                and coverage.get('saved_points') == coverage.get('expected_points') == 2
                and provenance.get('reference_context', {}).get('matched') is True
                and _matches(obs.get('current_parameters', {}), current, keys)):
            if row['analysis'].get('initial_optimization', {}).get('permitted') is True:
                return
            # A newer complete failed IQ at this setting supersedes an older one.
            break
    raise ValueError('First gate requires usable complete new-context IQ from this intent')


def gate(agent, tool, scan, action, batch):
    """Keep this intent on its declared readout branch and require fresh initial IQ."""
    if tool in {'sq.s21', 'sq.s21_zpa2d'}:
        raise ValueError('New readout context intent forbids another readout branch scan')
    if tool in {'sq.spectroscopy', 'sq.iqraw'}:
        return
    directory = agent.current()
    state = agent.p.state(directory)
    rows = []
    for item in state['attempts']:
        attempt = directory/item['path']
        obs = agent.p.read(attempt/'observation.json')
        if obs.get('provenance', {}).get('parallel_campaign') != str(batch):
            continue
        # The maintained route/quality rules take over after this first gate.
        if obs.get('tool') == 'sq.piamp' and obs.get('acquisition_coverage', {}).get('complete'):
            return
        if obs.get('tool') == 'sq.iqraw':
            rows.append(dict(observation=obs, analysis=agent.p.read(attempt/'analysis.json')))
    snapshot = agent.seed_snapshot(directory)
    q = next(q for q in snapshot['registry_snapshot'] if q['__name__'] == action['qubit'])
    require_current_iq(rows, dict(readout_frequency_hz=q['fread']*1e9,
        z_bias=q['ReadIn']['zpa'], drive_frequency_hz=q['f10']*1e9), batch)
