"""Bounded native 01 amplitude diagnostics with fixed saved pulse shape.

Only amplitude changes. PiHalf uses two separate, guarded native pulses; its
candidate is empirical for that sequence, not a proof of an ideal Rx(pi/2).
Repeated and alternating-phase sequences are observations, not Rabi fits.
"""
from copy import deepcopy
import itertools
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .cz_readout import fresh_binary_populations
from .cz_waveforms import NATIVE_CZ_REVISION
from .gates import bounded, finite, lower_operations, SLOT_GUARD_NS
from .storage import write_json

EXPERIMENTS = ('pair.pi01_rabi',)
SCAN_KEYS = {EXPERIMENTS[0]: {'target', 'gate', 'amplitudes', 'repetitions', 'phase_cycles', 'limits'}}
PROTOCOL = 'cz-pi01-rabi-v1'
THRESHOLDS = dict(minimum_points=9, minimum_fit_r2=.90, maximum_reduced_chi2=5.,
                  minimum_side_points=3, minimum_snr=5., maximum_relative_amplitude_se=.10,
                  minimum_halfcycle_intervals=3., alias_delta_chi2=9.)


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment not in EXPERIMENTS:
        raise ValueError('unknown Pi01 experiment')
    if cz is not None:
        raise ValueError('Pi01 amplitude probe cannot contain CZ')
    qs = tuple(qubits)
    if len(qs) != 2 or len(set(qs)) != 2 or not set(qs) <= devices.keys():
        raise ValueError('two distinct known endpoints required')
    if type(shots) is not int or not 256 <= shots <= 1000:
        raise ValueError('shots must be in [256,1000]')
    required = {'target', 'gate', 'amplitudes', 'limits'}
    if not isinstance(scan, dict) or not required <= scan.keys() or set(scan) - SCAN_KEYS[experiment]:
        raise ValueError('Pi01 scan fields differ from schema')
    target = scan['target']; gate = scan['gate']
    if target not in qs or gate not in ('PiGate', 'PiHalf'):
        raise ValueError('known target and native PiGate or PiHalf required')
    limits = scan['limits']
    if not isinstance(limits, dict) or set(limits) != {'amplitude'}:
        raise ValueError('explicit Pi01 amplitude limits required')
    bounds = limits['amplitude']
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError('amplitude limits require two finite bounds')
    bounds = [finite(value, 'amplitude limit') for value in bounds]
    if not 0. <= bounds[0] < bounds[1] <= 3.2:
        raise ValueError('amplitude limits must stay within [0,3.2] platform units')
    values = scan['amplitudes']
    if not isinstance(values, (list, tuple)) or not 9 <= len(values) <= 508:
        raise ValueError('Pi01 amplitudes require 9..508 distinct values')
    amplitudes = [bounded(value, bounds, 'Pi01 amplitude') for value in values]
    if len(set(amplitudes)) != len(amplitudes):
        raise ValueError('duplicate Pi01 amplitude')
    repetitions = scan.get('repetitions', [1])
    if (not isinstance(repetitions, (list, tuple)) or not repetitions or
            any(type(value) is not int or not 1 <= value <= 32 for value in repetitions) or
            len(set(repetitions)) != len(repetitions)):
        raise ValueError('repetitions require distinct integers in [1,32]')
    cycles = scan.get('phase_cycles', ['same'])
    if (not isinstance(cycles, (list, tuple)) or not cycles or
            any(value not in ('same', 'alternating') for value in cycles) or len(set(cycles)) != len(cycles)):
        raise ValueError('phase_cycles require distinct same or alternating values')
    if 4 + len(amplitudes) * len(repetitions) * len(cycles) > 512:
        raise ValueError('Pi01 plan exceeds 512-point budget')
    settings = devices[target][gate]
    length = finite(settings['length'], 'native pulse length')
    if length <= 0:
        raise ValueError('native pulse length must be positive')
    shape = dict(target=target, gate=gate, frequency_hz=finite(devices[target]['f10'], 'f10') * 1e9,
                 length_ns=length, alpha=finite(settings.get('alpha', 0.), 'native alpha'),
                 configured_amplitude=finite(settings['amp'], 'configured amplitude'),
                 zpa=finite(settings.get('zpa', 0.), 'native zpa'), native_support_ns=3 * length,
                 slot_guard_ns=lower_operations([],devices)['slot_guard_ns'])
    if 'virtual_z_correction_rad' in settings:
        shape['virtual_z_correction_rad']=finite(settings['virtual_z_correction_rad'],'PiHalf virtual Z correction')
    points = []

    def add(operations, **coordinates):
        ir = lower_operations(operations, {q: devices[q] for q in qs})
        if ir['duration_ns'] > 80000:
            raise ValueError('Pi01 sequence exceeds 80000 ns duration budget')
        points.append(dict(index=len(points), coordinates=coordinates, operations=operations))

    for bits in ('00', '01', '10', '11'):
        add([dict(op='xy', qubit=q, gate='PiGate', phase_rad=0.) for q, bit in zip(qs, bits) if bit == '1'],
            role='reference', prepared_bits=bits)
    for amplitude, repetition, cycle in itertools.product(amplitudes, repetitions, cycles):
        count = repetition * (2 if gate == 'PiHalf' else 1)
        phases = [math.pi if cycle == 'alternating' and k % 2 else 0. for k in range(count)]
        add([dict(op='xy', qubit=target, gate=gate, phase_rad=phase,
                  amp=amplitude, amplitude_limits=list(bounds)) for phase in phases],
            role='signal', target=target, gate=gate, amplitude=amplitude,
            repetitions=repetition, phase_cycle=cycle, pulse_count=count, phases_rad=phases)
    return dict(schema_version=1, experiment=experiment, qubits=list(qs), scan=deepcopy(scan),
                shots=shots, cz=None, points=points, expected_points=len(points),
                total_shots=len(points) * shots, units=dict(time='ns', phase='rad', amplitude='platform amplitude'),
                compiler_revision=NATIVE_CZ_REVISION, protocol=PROTOCOL, pi01_pulse_shape=shape,
                gate_verified=False)


def _rabi_fit(rows, plan, fresh, complete):
    base = sorted([row for row in rows if row.get('role') == 'signal' and
                   row.get('repetitions') == 1 and row.get('phase_cycle') == 'same' and
                   'nominal_p1' in row], key=lambda row: row['amplitude'])
    flags = dict(complete_acquisition=complete, fresh_references=bool(fresh.get('readout_separated')),
                 base_same_phase_curve=len(base) == len(plan['scan']['amplitudes']),
                 sufficient_points=len(base) >= THRESHOLDS['minimum_points'], zero_amplitude_anchor=False,
                 fit_identifiable=False, model_compatible=False, internal_resolved_peak=False,
                 amplitude_uncertainty=False, alias_resolved_in_band=False)
    result = dict(gate=plan['scan']['gate'], target=plan['scan']['target'], flags=flags,
                  candidate_scope='guarded_two_PiHalf_pulse_amplitude' if plan['scan']['gate'] == 'PiHalf'
                      else 'single_PiGate_amplitude',
                  identifiable=False, candidate_amplitude=None, candidate_amplitude_se=None,
                  applied=False, calibration_verified=False, fit=None, residuals=[],
                  alias_search_scope=dict(above_nyquist_excluded=False,
                      note='Only the resolvable sampled band is searched; fresh finer points are needed to exclude faster aliases.'))
    if len(base) < THRESHOLDS['minimum_points']:
        return result
    a = np.array([row['amplitude'] for row in base])
    y = np.array([row['nominal_p1'] for row in base])
    se = np.array([max(row['nominal_p1_se'], .5 / plan['shots']) for row in base])
    flags['zero_amplitude_anchor'] = abs(float(a[0])) <= 1e-12
    # Reuse only the bounded numerical sin² frequency profiler, not Pi21 physics.
    from .cz_pi21 import _frequency_search
    model, aliases = _frequency_search(a, y, se)
    if model is None:
        return result
    peak = model['pi21_amplitude']; peak_se = model['pi21_amplitude_se']
    residuals = np.asarray(model['residuals'])
    r2 = model['fit_r2']
    flags['fit_identifiable'] = model['fit_rank'] == 3 and np.isfinite(peak_se) and model['contrast'] > 0.
    flags['model_compatible'] = r2 >= THRESHOLDS['minimum_fit_r2'] and model['reduced_chi2'] <= THRESHOLDS['maximum_reduced_chi2']
    lower = np.where(a < peak)[0]; upper = np.where(a > peak)[0]
    nearest = int(np.argmin(abs(a - peak)))
    enough = len(lower) >= THRESHOLDS['minimum_side_points'] and len(upper) >= THRESHOLDS['minimum_side_points']
    turnover = False
    if enough:
        left = int(lower[np.argmin(y[lower])]); right = int(upper[np.argmin(y[upper])])
        turnover = min((y[nearest] - y[left]) / math.hypot(se[nearest], se[left]),
                       (y[nearest] - y[right]) / math.hypot(se[nearest], se[right])) >= THRESHOLDS['minimum_snr']
    flags['internal_resolved_peak'] = bool(enough and turnover and peak > 0. and
        float(np.max(np.diff(a))) <= peak / THRESHOLDS['minimum_halfcycle_intervals'])
    flags['amplitude_uncertainty'] = bool(peak > 0. and 0. < peak_se <= THRESHOLDS['maximum_relative_amplitude_se'] * peak)
    alternatives = [item for item in aliases[1:] if abs(item['omega'] - model['omega']) > .05 * model['omega']
                    and item['delta_chi2'] <= THRESHOLDS['alias_delta_chi2']]
    flags['alias_resolved_in_band'] = not alternatives
    result.update(fit=dict(offset=model['offset'], contrast=model['contrast'], omega=model['omega'], scale=model['scale'],
                           model='offset+contrast*sin(omega*amplitude/scale)^2'),
                  fit_r2=r2, reduced_chi2=model['reduced_chi2'], residuals=residuals.tolist(),
                  sampled_amplitudes=a.tolist(), empirical_first_maximum_amplitude=peak,
                  alias_candidates=[dict(first_maximum_amplitude=item['pi21_amplitude'], delta_chi2=item['delta_chi2']) for item in aliases])
    result['identifiable'] = all(flags.values())
    if result['identifiable']:
        result.update(candidate_amplitude=peak, candidate_amplitude_se=peak_se)
    return result


def summarize(plan, records, directory=None):
    if plan['experiment'] not in EXPERIMENTS:
        raise ValueError('unknown Pi01 experiment')
    if len(records) > len(plan['points']):
        raise ValueError('more Pi01 records than planned points')
    native_valid = all(type(record.get('index', i)) is int and record.get('index', i) == i and
        record.get('analysis', {}).get('accepted_shape') is not False and
        not record.get('analysis', {}).get('analysis_error') for i, record in enumerate(records))
    fresh, populations = fresh_binary_populations(plan, records, directory)
    complete = len(records) == len(plan['points']) and native_valid and not fresh.get('population_analysis_error')
    from .cz_prerequisite_plotting import _acquisition_origin
    out = dict(experiment=plan['experiment'], qubits=list(plan['qubits']), protocol=PROTOCOL,
               completed_points=len(records), expected_points=len(plan['points']), complete=complete,
               status='needs_review', rows=[], metrics=dict(fresh_readout=fresh, diagnostic_thresholds=dict(THRESHOLDS)),
               data_origin=_acquisition_origin(plan, records, directory), pi01_pulse_shape=deepcopy(plan['pi01_pulse_shape']),
               gate_verified=False, gate_fidelity_measured=False, leakage_measured=False,
               readout_correction_applied=False, parameters_applied=False,
               caveats=['Nominal binary populations include preparation and readout errors; no SPAM correction or gate fidelity is measured.',
                   'Frequency, alpha, pulse length and physical operating point stay fixed; only signal-pulse amplitude changes.',
                   'PiHalf uses two separate 3L-support pulses with the saved slot guard, not a seamless ideal 2×pi/2 rotation. Detuning and idle ZZ can affect its empirical candidate.',
                   'Repeated and alternating-phase curves are error-amplification diagnostics, not independently calibrated rotations or fits to the base Rabi model.',
                   'Fit SE covers sampling and model residuals, excluding shared classifier uncertainty, drift and systematic error; higher-than-Nyquist aliases remain unexcluded.'])
    for i, point in enumerate(plan['points'][:len(records)]):
        row = dict(point['coordinates'], record_index=i)
        if populations is not None and native_valid:
            population = populations[i]
            p = population['probabilities']
            marginals = {plan['qubits'][0]: p['10'] + p['11'], plan['qubits'][1]: p['01'] + p['11']}
            row.update(joint=population, marginals=marginals, shots=plan['shots'],
                       population_source='fresh_same_batch_binary_references')
            if row['role'] == 'signal':
                value = marginals[row['target']]
                row.update(nominal_p1=value, nominal_p1_se=math.sqrt(value * (1 - value) / plan['shots']))
        out['rows'].append(row)
    fit = _rabi_fit(out['rows'], plan, fresh, complete)
    out['metrics']['pi01_rabi'] = fit
    if fit['identifiable']:
        out['status'] = 'characterized'
    if not complete:
        out['status'] = 'incomplete'
    return out


def render(plan, records, destination, directory=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report = summarize(plan, records, directory)
    signals = [row for row in report['rows'] if row.get('role') == 'signal' and 'nominal_p1' in row]
    if not signals:
        return dict(rendered=False, reason='No raw-validated current-reference binary populations')
    groups = {}
    for row in signals:
        groups.setdefault((row['repetitions'], row['phase_cycle']), []).append(row)
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    fit = report['metrics']['pi01_rabi']; origin = report['data_origin']; panels = []
    cols = min(2, len(groups)); rows = math.ceil(len(groups) / cols)
    with plt.rc_context({'font.family': 'sans-serif', 'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False}):
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows), layout='constrained', squeeze=False)
        try:
            for ax, ((repetition, cycle), group) in zip(axes.flat, groups.items()):
                group = sorted(group, key=lambda row: row['amplitude'])
                x = np.array([row['amplitude'] for row in group]); y = [row['nominal_p1'] for row in group]
                ax.errorbar(x, y, yerr=[row['nominal_p1_se'] for row in group], fmt='o', ms=4,
                            color='#3973a6', lw=.9, capsize=2, label='Same-batch binary P(1)')
                if repetition == 1 and cycle == 'same' and fit['fit']:
                    model = fit['fit']; grid = np.linspace(min(x), max(x), 400)
                    ax.plot(grid, model['offset'] + model['contrast'] * np.sin(model['omega'] * grid / model['scale']) ** 2,
                            color='#31887d', lw=1.3, ls='-' if fit['identifiable'] else '--', label='Empirical base sin² fit')
                    if fit['identifiable']:
                        ax.axvline(fit['candidate_amplitude'], color='#31887d', ls='--', lw=1,
                                   label=f'Candidate {fit["candidate_amplitude"]:.4g} ± {fit["candidate_amplitude_se"]:.2g}')
                ax.set(xlabel='Pulse amplitude (platform units)', ylabel=f'Nominal binary P(1), {plan["scan"]["target"]}',
                       title=f'{plan["scan"]["gate"]}: repeats={repetition}, {cycle}, pulses={group[0]["pulse_count"]}', ylim=(-.05, 1.05))
                ax.legend(fontsize=8)
                panels.append(dict(kind='pi01_amplitude', repetitions=repetition, phase_cycle=cycle,
                    pulse_count=group[0]['pulse_count'], xlabel='Pulse amplitude (platform units)',
                    sample_count=len(group), error_bars='Binomial standard error (1 SE); shared reference and drift uncertainty excluded',
                    base_rabi_fit=repetition == 1 and cycle == 'same',
                    amplitudes=x.tolist(), nominal_p1=y))
            for ax in list(axes.flat)[len(groups):]:
                ax.set_visible(False)
            prefix = {'synthetic': 'SYNTHETIC TEST DATA | ', 'real': 'MEASURED DATA | '}.get(origin, 'PROVENANCE UNVERIFIED | ')
            shape = plan['pi01_pulse_shape']
            fig.suptitle(prefix + plan['experiment'] + f' | {shape["target"]}, {shape["frequency_hz"] / 1e9:.6f} GHz, L={shape["length_ns"]:g} ns, alpha={shape["alpha"]:.5g}', fontsize=12)
            fig.supxlabel('Nominal binary populations include SPAM; not gate fidelity. No parameter applied.\n'
                          f'Each XY support=3L, guard={shape["slot_guard_ns"]:g} ns. PiHalf pair is guarded; repeat/phase-cycle curves are diagnostics.', fontsize=8)
            fig.canvas.draw(); paths = {}
            with tempfile.TemporaryDirectory(prefix='.pi01-figure-', dir=destination.parent) as temporary:
                for suffix in ('.png', '.svg', '.pdf'):
                    temp = Path(temporary) / ('figure' + suffix); path = destination.with_suffix(suffix)
                    fig.savefig(temp, dpi=300); os.replace(temp, path); paths[suffix[1:]] = str(path)
            write_json(destination.with_suffix('.figure.json'), dict(schema_version=1, experiment=plan['experiment'],
                data_origin=origin, recorded_points=len(records), planned_points=len(plan['points']), complete=report['complete'],
                status=report['status'], protocol=PROTOCOL, gate_verified=False, gate_fidelity_measured=False,
                pulse_shape=shape, panels=panels, candidate_amplitude=fit['candidate_amplitude'],
                candidate_amplitude_se=fit['candidate_amplitude_se'], candidate_scope=fit['candidate_scope'],
                flags=fit['flags'], alias_search_scope=fit['alias_search_scope'], missing_data='No missing amplitudes or raw observations imputed'))
            return dict(rendered=True, **paths, panels=panels)
        finally:
            plt.close(fig)
