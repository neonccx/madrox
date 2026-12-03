"""Explicit shared-XY frequency plans; no hardware access or guessed passbands."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = 'shared-xy-lo-v1'
EVIDENCE_ROLES = {'zero', 'sideband', 'pulse_response', 'server_loaded',
                  'isolated_quality', 'parallel_quality'}
REQUIRED_METRICS = {'zero': {'lo_leakage_dbc'}, 'sideband': {'image_leakage_dbc'},
    'pulse_response': {'amplitude_error', 'phase_error_rad', 'post_correction_peak_fraction'},
    'server_loaded': set(), 'isolated_quality': {'gate_error_upper'},
    'parallel_quality': {'gate_error_upper', 'degradation_upper'}}


class FrequencyCoverageError(ValueError):
    """This group needs another qualified frequency plan or legacy execution."""


def plan_digest(plan):
    body = {key: value for key, value in plan.items() if key != 'qualification'}
    return context_digest(body)


def context_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name+' must be a finite number')
    return float(value)


def _evidence(reference, root):
    if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
        raise ValueError('evidence requires a relative path and sha256')
    relative = Path(reference['path'])
    base = Path(root).resolve()
    path = (base / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(base):
        raise ValueError('evidence must stay inside its relative batch bundle')
    if not path.is_file() or path.stat().st_size > 32*1024**2:
        raise ValueError('missing or oversized evidence file')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference['sha256']:
        raise ValueError('evidence hash mismatch: '+str(relative))
    return payload


def _physical_evidence(role, reference, root, digest, hardware_hash, approved_groups):
    evidence = json.loads(_evidence(reference, root))
    if (evidence.get('schema_version') != 'xy-lo-evidence-v1' or evidence.get('role') != role
            or evidence.get('synthetic') is not False or evidence.get('status') != 'passed'
            or evidence.get('plan_sha256') != digest):
        raise ValueError('physical evidence schema/status/context invalid: '+role)
    if evidence.get('hardware_context_sha256') != hardware_hash:
        raise ValueError('physical evidence hardware context mismatch: '+role)
    sources = evidence.get('measurement_sources')
    if not isinstance(sources, list) or not sources:
        raise ValueError('physical evidence requires real measurement sources: '+role)
    for source in sources:
        metadata = json.loads(_evidence(source, root))
        if (metadata.get('synthetic') is not False or metadata.get('source') != 'real_quantum_hardware'
                or metadata.get('complete') is not True or not metadata.get('measurement_id')):
            raise ValueError('physical evidence source is incomplete or synthetic: '+role)
    acceptance = evidence.get('acceptance', {})
    if not REQUIRED_METRICS[role] <= set(acceptance):
        raise ValueError('physical evidence missing acceptance metrics: '+role)
    for name, metric in acceptance.items():
        value = _number(metric.get('value'), name)
        maximum = _number(metric.get('maximum'), name+' maximum')
        if name in {'amplitude_error', 'phase_error_rad', 'post_correction_peak_fraction', 'gate_error_upper'} and (value < 0 or maximum < 0):
            raise ValueError('physical evidence metric outside nonnegative range: '+name)
        if name in {'post_correction_peak_fraction', 'gate_error_upper'} and (value > 1 or maximum > 1):
            raise ValueError('physical evidence metric outside unit range: '+name)
        if value > maximum:
            raise ValueError('physical evidence fails acceptance: '+role+' '+name)
    if role == 'parallel_quality' and evidence.get('approved_groups') != approved_groups:
        raise ValueError('parallel evidence group scope mismatch')


def validate_frequency_plan(plan, *, for_execution=False, evidence_root=None, now=None, live_context=None):
    if not isinstance(plan, dict) or plan.get('schema_version') != SCHEMA or not plan.get('id'):
        raise ValueError('invalid shared XY frequency plan schema/id')
    try:
        expiry = datetime.fromisoformat(plan['valid_until'].replace('Z', '+00:00'))
    except (KeyError, AttributeError, ValueError) as exc:
        raise ValueError('frequency plan needs an explicit valid_until') from exc
    if expiry.tzinfo is None or expiry <= (now or datetime.now(timezone.utc)):
        raise ValueError('frequency plan expired or missing timezone')
    sources = plan.get('sources')
    if not isinstance(sources, dict) or not sources:
        raise ValueError('frequency plan requires source/channel coverage')
    for source, spec in sources.items():
        if not isinstance(source, str) or not source or not isinstance(spec, dict):
            raise ValueError('invalid source specification')
        lo = _number(spec.get('lo_ghz'), 'lo_ghz')
        if not 0 < lo < 20:
            raise ValueError('LO outside native frequency contract')
        _number(spec.get('power_dbm'), 'power_dbm')
        if not isinstance(spec.get('channels'), dict) or not spec['channels']:
            raise ValueError('source requires explicit channel limits')
        for channel, limits in spec['channels'].items():
            if not isinstance(channel, str) or not isinstance(limits, dict):
                raise ValueError('invalid channel limits')
            period = _number(limits.get('sample_period_ns'), 'sample_period_ns')
            amplitude = _number(limits.get('max_pre_correction_amplitude'), 'max_pre_correction_amplitude')
            tolerance = _number(limits.get('max_out_of_band_fraction'), 'max_out_of_band_fraction')
            if period <= 0 or amplitude <= 0 or not 0 <= tolerance < 1:
                raise ValueError('invalid sample/amplitude/spectral limits')
            bands = limits.get('if_bands_ghz')
            if not isinstance(bands, list) or not bands:
                raise ValueError('explicit IF bands required')
            for band in bands:
                if not isinstance(band, list) or len(band) != 2:
                    raise ValueError('IF bands must contain [low, high] pairs')
                low, high = [_number(value, 'IF band') for value in band]
                if not -.5/period < low < high < .5/period:
                    raise ValueError('IF band exceeds declared sampling Nyquist range')
    digest = plan_digest(plan)
    qualified = False; execution_scope = {}
    if for_execution:
        if evidence_root is None or 'qualification' not in plan:
            raise ValueError('hardware execution requires bound qualification evidence')
        record = json.loads(_evidence(plan['qualification'], evidence_root))
        if (record.get('schema_version') != 'shared-xy-lo-qualification-v1'
                or record.get('status') != 'passed' or record.get('plan_sha256') != digest):
            raise ValueError('qualification does not match the current frequency profile/plan')
        if set(record.get('evidence', {})) != EVIDENCE_ROLES:
            raise ValueError('qualification requires zero/sideband/pulse/server/isolated/parallel evidence')
        if (not isinstance(live_context, dict) or live_context.get('schema_version') != 'xy-hardware-attestation-v1'
                or live_context.get('status') != 'verified' or live_context.get('synthetic') is not False):
            raise ValueError('fresh verified live hardware context is required')
        try:
            observed = datetime.fromisoformat(live_context['observed_at'])
            valid_until = datetime.fromisoformat(live_context['valid_until'])
            current = now or datetime.now(timezone.utc)
            if observed.tzinfo is None or valid_until.tzinfo is None or not observed <= current < valid_until:
                raise ValueError('live hardware context is expired or not current')
        except (KeyError, TypeError) as exc:
            raise ValueError('live hardware context needs explicit observation/validity times') from exc
        hardware_hash = context_digest(live_context.get('sources'))
        if record.get('hardware_context_sha256') != hardware_hash:
            raise ValueError('live hardware context differs from qualification')
        for source, spec in sources.items():
            loaded = live_context.get('sources', {}).get(source, {})
            if loaded.get('power_dbm') != spec['power_dbm']:
                raise ValueError('loaded source power does not match declared power')
            for channel, limits in spec['channels'].items():
                state = loaded.get('channels', {}).get(channel, {})
                if state.get('sample_period_ns') != limits['sample_period_ns']:
                    raise ValueError('loaded channel sample context mismatch')
                _number(state.get('q_delay_ns'), 'loaded Q delay')
                ids = state.get('correction_ids', {})
                if not all(ids.get(k) for k in ['zero', 'sideband', 'pulse_response']):
                    raise ValueError('live context lacks loaded correction identities')
                if not state.get('correction_data_sha256') or not state.get('filter_settings'):
                    raise ValueError('live context lacks correction/filter identity')
        groups = record.get('approved_groups')
        contexts = record.get('request_contexts')
        if (not isinstance(groups, list) or not groups or not all(isinstance(g, list) and g for g in groups)
                or not isinstance(contexts, dict) or not contexts):
            raise ValueError('qualification needs explicit request contexts and approved groups')
        for role, reference in record['evidence'].items():
            _physical_evidence(role, reference, evidence_root, digest, hardware_hash, groups)
        execution_scope = dict(approved_groups=groups, qualified_request_contexts=contexts,
                               hardware_context_sha256=hardware_hash)
        qualified = True
    return dict(id=plan['id'], sha256=digest, physical_execution_qualified=qualified,
                scope='Native pre-correction waveform checks; analog quality requires bound physical qualification',
                **execution_scope)


def check_execution_scope(entries, wiring, metadata, patched_device):
    if not metadata['physical_execution_qualified']:
        return
    group = sorted(entry['qubit'] for entry in entries)
    if group not in metadata['approved_groups']:
        raise FrequencyCoverageError('parallel group has no matching physical qualification')
    for entry in entries:
        device = {key: value for key, value in patched_device(entry).items() if key != 'fc'}
        point = {key: value for key, value in entry['point'].items() if key != 'patches'}
        digest = context_digest(dict(device=device, wiring=wiring, point=point))
        if metadata['qualified_request_contexts'].get(entry['qubit']) != digest:
            raise FrequencyCoverageError('request pulse/calibration context changed: '+entry['qubit'])


def apply_frequency_plan(entries, signatures, plan):
    result = deepcopy(entries)
    affected = {}
    for entry, signature in zip(result, signatures):
        carrier = next(c for c in signature['carriers'] if c['kind'] == 'xy')
        if not carrier['active_waveform']:
            continue
        spec = plan['sources'].get(carrier['source'])
        if spec is None:
            continue
        channel = ' '.join(signature['channels']['xy'])
        limits = spec['channels'].get(channel)
        if limits is None:
            raise FrequencyCoverageError('missing fixed-LO channel coverage: '+channel)
        intermediate = carrier['frequency_ghz']-spec['lo_ghz']
        if not any(low <= intermediate <= high for low, high in limits['if_bands_ghz']):
            raise FrequencyCoverageError('IF center outside declared coverage: '+entry['qubit'])
        entry['point'].setdefault('patches', {})['fc'] = spec['lo_ghz']
        affected[entry['qubit']] = dict(channel=channel, source=carrier['source'],
            requested_lo_ghz=carrier['carrier_ghz'], applied_lo_ghz=spec['lo_ghz'],
            rf_ghz=carrier['frequency_ghz'], if_ghz=intermediate,
            declared_lo_power_dbm=spec['power_dbm'])
    return result, affected


def check_waveform_coverage(sequence, plan, affected):
    import envelopes.envelopes_cpp as ec
    reports = {}
    for qubit, change in affected.items():
        limits = plan['sources'][change['source']]['channels'][change['channel']]
        native = sequence.channels[(qubit, 'xy')].build()
        period = limits['sample_period_ns']
        if (float(native.end())-float(native.start()))/period > 2_000_000:
            raise FrequencyCoverageError('waveform too long for bounded spectral preview: '+qubit)
        _, waveform = ec.decode_envelope(native, ec.WaveCache(period))
        waveform = np.asarray(waveform, dtype=np.complex128)
        if not waveform.size or not np.isfinite(waveform).all():
            raise FrequencyCoverageError('invalid native waveform: '+qubit)
        peak = float(max(np.max(np.abs(waveform.real)), np.max(np.abs(waveform.imag))))
        if peak > limits['max_pre_correction_amplitude']:
            raise FrequencyCoverageError('native amplitude exceeds declared coverage: '+qubit)
        energy = np.abs(np.fft.fft(waveform))**2
        # Native complex modulation has the opposite sign to signed physical IF.
        frequencies = -np.fft.fftfreq(len(waveform), d=period)
        accepted = np.zeros(len(waveform), dtype=bool)
        for low, high in limits['if_bands_ghz']:
            accepted |= (frequencies >= low) & (frequencies <= high)
        total = float(energy.sum())
        outside = float(energy[~accepted].sum()/total) if total else 0.
        if outside > limits['max_out_of_band_fraction']:
            raise FrequencyCoverageError('pulse spectral energy exceeds declared IF coverage: '+qubit)
        reports[qubit] = dict(pre_correction_iq_peak=peak, out_of_band_fraction=outside,
                              sample_period_ns=period, analog_quality_verified=False)
    return reports
