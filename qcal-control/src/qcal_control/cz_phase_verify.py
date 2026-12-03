"""Both-endpoint phase convention diagnostics using current-batch raw references.

No CZ pulse, parameter update, prerequisite acceptance or gate fidelity is implied.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .analysis import fit_phase, marginals, wrap_phase
from .cz_readout import fresh_binary_populations
from .cz_waveforms import NATIVE_CZ_REVISION
from .gates import finite, lower_operations
from .provenance import acquisition_origin
from .storage import read_json, write_json

EXPERIMENTS = ('pair.phase_verify',)
SCAN_KEYS = {'pair.phase_verify': {'angles_rad'}}
BETAS = (0., math.pi/2)
THRESHOLDS = dict(minimum_visibility=.2, maximum_phase_error_rad=.2,
                  maximum_phase_se_rad=.15, maximum_axis_error_rad=.2)


def _xy(qubit, gate='PiHalf', phase=0.):
    return dict(op='xy', qubit=qubit, gate=gate, phase_rad=phase)


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment not in EXPERIMENTS:
        raise ValueError('unknown pair phase experiment')
    if cz is not None:
        raise ValueError('pair phase verification cannot contain a CZ pulse')
    qs = tuple(qubits)
    if len(qs) != 2 or len(set(qs)) != 2 or not set(qs) <= devices.keys():
        raise ValueError('two distinct known endpoints required')
    if type(shots) is not int or not 256 <= shots <= 1000:
        raise ValueError('shots must be in [256,1000]')
    if not isinstance(scan, dict) or set(scan) != SCAN_KEYS[experiment]:
        raise ValueError('scan requires angles_rad only')
    values = scan['angles_rad']
    if not isinstance(values, (list, tuple)) or not 4 <= len(values) <= 127:
        raise ValueError('4 to 127 distinct phase angles required')
    angles = [finite(value, 'angle_rad') for value in values]
    canonical = np.mod(angles, 2*math.pi)
    if any(abs(wrap_phase(a-b)) < 1e-10 for i,a in enumerate(canonical) for b in canonical[:i]):
        raise ValueError('duplicate physical phase angle')
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(angles)),np.cos(angles),np.sin(angles)))) < 3:
        raise ValueError('phase angles are not identifiable')
    points = []

    def add(operations, **coordinates):
        if lower_operations(operations, devices)['duration_ns'] > 80000:
            raise ValueError('sequence exceeds 80000 ns budget')
        points.append(dict(index=len(points), coordinates=coordinates, operations=operations))

    for bits in ('00','01','10','11'):
        add([_xy(q, 'PiGate') for q,bit in zip(qs,bits) if bit == '1'],
            role='reference', prepared_bits=bits)
    for target in qs:
        for angle in angles:
            for beta in BETAS:
                add([_xy(target), dict(op='vz', qubit=target, angle_rad=angle), _xy(target, phase=beta)],
                    role='signal', target=target, angle_rad=angle, analysis_phase_rad=beta)
    return dict(schema_version=1, experiment=experiment, qubits=list(qs), scan=deepcopy(scan),
                shots=shots, cz=None, points=points, expected_points=len(points),
                total_shots=len(points)*shots, units=dict(phase='rad', time='ns', amplitude='platform amplitude'),
                compiler_revision=NATIVE_CZ_REVISION, protocol='pair-phase-convention-v1', gate_verified=False)


def summarize(plan, records, directory=None):
    if plan['experiment'] not in EXPERIMENTS:
        raise ValueError('unknown pair phase experiment')
    if len(records) > len(plan['points']):
        raise ValueError('more records than planned points')
    qs = plan['qubits']
    complete = len(records) == len(plan['points'])
    native_valid = all(record.get('index', index) == index and
        record.get('analysis', {}).get('accepted_shape') is not False and
        not record.get('analysis', {}).get('analysis_error') for index,record in enumerate(records))
    fresh, populations = fresh_binary_populations(plan, records, directory)
    if not native_valid or fresh.get('population_analysis_error'):
        complete = False
    ready = complete and native_valid and fresh['readout_separated'] and populations is not None
    out = dict(experiment=plan['experiment'], qubits=list(qs), complete=complete,
        completed_points=len(records), expected_points=len(plan['points']), status='needs_review',
        gate_verified=False, gate_fidelity_measured=False, leakage_measured=False,
        phase_convention_consistent=False, phase_compensation_applied=False,
        metrics=dict(fresh_readout=fresh, diagnostic_thresholds=dict(THRESHOLDS)),
        quadrature_fits={q:[] for q in qs}, phase_axis_check={}, rows=[],
        protocol='pair-phase-convention-v1', readout_correction_applied=False,
        caveats=['Same-batch nominal preparation and binary discrimination include SPAM; saved Registry populations are unchanged.',
                 'Phase errors and standard errors are diagnostics; no prerequisite, hardware setting or gate fidelity is accepted automatically.',
                 'Fit errors include shot sampling and fringe residuals, excluding shared classifier uncertainty and between-task drift.'])
    for index,point in enumerate(plan['points'][:len(records)]):
        row = dict(point['coordinates'], record_index=index)
        if populations is not None:
            population = populations[index]
            row.update(joint=population, marginals=marginals(population), shots=plan['shots'],
                       classifier_source='same_batch_reference_first_half')
            if row.get('role') == 'signal':
                p = row['marginals'][row['target']]
                row.update(nominal_p1=p, nominal_p1_se=math.sqrt(p*(1-p)/plan['shots']))
        out['rows'].append(row)
    for q in qs:
        fits = out['quadrature_fits'][q]
        for beta in BETAS:
            selected = [r for r in out['rows'] if r.get('role') == 'signal' and r.get('target') == q
                        and r.get('analysis_phase_rad') == beta and 'nominal_p1' in r]
            fit = dict(target=q, analysis_phase_rad=beta, expected_fringe_phase_rad=-beta, fit_axis='angle_rad',
                       phase_rad=None, phase_se_rad=None, phase_error_rad=None, visibility=None,
                       identifiable=False, consistent=False, complete_axis=len(selected) == len(plan['scan']['angles_rad']))
            try:
                measured = fit_phase([r['angle_rad'] for r in selected], [r['nominal_p1'] for r in selected], plan['shots'])
                fit.update(measured)
                fit['model'] = 'offset+amplitude*cos(angle_rad+phase)'
                fit['phase_error_rad'] = wrap_phase(fit['phase_rad']+beta)
                fit['identifiable'] = bool(ready and fit['complete_axis'] and measured['identifiable'])
                fit['consistent'] = bool(fit['identifiable'] and fit['visibility'] >= THRESHOLDS['minimum_visibility']
                    and abs(fit['phase_error_rad']) <= THRESHOLDS['maximum_phase_error_rad']
                    and fit['phase_se_rad'] <= THRESHOLDS['maximum_phase_se_rad'])
            except (ValueError, np.linalg.LinAlgError) as exc:
                fit['analysis_error'] = str(exc)
            fits.append(fit)
        check = dict(target=q, expected_separation_rad=-math.pi/2, measured_separation_rad=None,
                     separation_error_rad=None, separation_se_rad=None, common_offset_rad=None,
                     identifiable=all(f['identifiable'] for f in fits), consistent=False,
                     phase_compensation_applied=False, gate_fidelity_measured=False)
        if all(f['phase_rad'] is not None for f in fits):
            separation = wrap_phase(fits[1]['phase_rad']-fits[0]['phase_rad'])
            error = wrap_phase(separation+math.pi/2)
            check.update(measured_separation_rad=separation, separation_error_rad=error,
                separation_se_rad=math.hypot(*(f['phase_se_rad'] for f in fits)),
                common_offset_rad=wrap_phase(fits[0]['phase_error_rad']+
                    wrap_phase(fits[1]['phase_error_rad']-fits[0]['phase_error_rad'])/2),
                consistent=bool(check['identifiable'] and all(f['consistent'] for f in fits)
                    and abs(error) <= THRESHOLDS['maximum_axis_error_rad']))
        out['phase_axis_check'][q] = check
    out['phase_convention_consistent'] = bool(ready and all(c['consistent'] for c in out['phase_axis_check'].values()))
    if out['phase_convention_consistent']:
        out['status'] = 'characterized'
    if not complete:
        out['status'] = 'incomplete'
    return out


def render(plan, records, destination, directory=None):
    if not records:
        return dict(rendered=False, reason='No saved observations; no substitute figure generated')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report = summarize(plan, records, directory)
    state = dict(records=records)
    interface = {}
    if directory is not None:
        for name, target in (('run.json', state), ('interface.json', interface)):
            path = Path(directory)/name
            if path.is_file():
                target.update(read_json(path))
    origin = acquisition_origin(plan, state, interface)
    prefix = 'SYNTHETIC TEST DATA | ' if origin == 'synthetic' else 'UNVERIFIED ORIGIN | ' if origin != 'real' else ''
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    panels = []
    with plt.rc_context({'font.family':'sans-serif', 'font.size':9, 'svg.fonttype':'none', 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False, 'legend.frameon':False}):
        fig, axes = plt.subplots(2, 2, figsize=(11.,7.8), squeeze=False, layout='constrained')
        try:
            for row_index,q in enumerate(plan['qubits']):
                for column,beta in enumerate(BETAS):
                    ax = axes[row_index,column]
                    rows = sorted([r for r in report['rows'] if r.get('target') == q and
                        r.get('analysis_phase_rad') == beta and 'nominal_p1' in r], key=lambda r:r['angle_rad'])
                    fit = report['quadrature_fits'][q][column]
                    x = [math.degrees(r['angle_rad']) for r in rows]
                    y = [r['nominal_p1'] for r in rows]
                    se = [r['nominal_p1_se'] for r in rows]
                    if rows:
                        ax.errorbar(x,y,yerr=se,fmt='o',ms=4,lw=.9,capsize=2,color='#3973a6',label='Fresh nominal P(1)')
                    else:
                        ax.text(.5,.5,'No valid saved observations',ha='center',va='center',transform=ax.transAxes)
                    if fit['phase_rad'] is not None and len(x) >= 4:
                        grid = np.linspace(min(x),max(x),200)
                        ax.plot(grid,fit['offset']+.5*fit['visibility']*np.cos(np.deg2rad(grid)+fit['phase_rad']),
                                color='#31887d',lw=1.,label='Fringe fit')
                    ax.set(xlabel='Virtual Z angle (deg)', ylabel=f'Nominal P(1), {q}', ylim=(-.05,1.05),
                           title=f'{q}: analysis axis {math.degrees(beta):g} deg')
                    if rows:
                        ax.legend(fontsize=8)
                    ax.text(.02,.97,'Convention consistent' if fit['consistent'] else 'Needs review',
                            transform=ax.transAxes,va='top',fontsize=8)
                    panels.append(dict(target=q, analysis_phase_rad=beta, xlabel='Virtual Z angle (deg)',
                        sample_count=len(rows), x_deg=x, value=y, se=se,
                        error_bars='Binomial 1 SE; shared classifier uncertainty excluded',
                        expected_fringe_phase_rad=-beta, identifiable=fit['identifiable'], consistent=fit['consistent']))
            fig.suptitle(prefix+'Pair phase convention | '+' / '.join(plan['qubits']), fontsize=12)
            coverage=f'{len(records)}/{len(plan["points"])} saved points'
            if not report['complete']:
                coverage='PARTIAL / INVALID ACQUISITION | '+coverage
            fig.supxlabel(coverage+'\nSame-batch nominal references include SPAM; not gate fidelity; no hardware phase update.', fontsize=8)
            fig.canvas.draw()
            paths = {}
            with tempfile.TemporaryDirectory(prefix='.pair-phase-', dir=destination.parent) as temporary:
                for suffix in ('.png','.svg','.pdf'):
                    path=destination.with_suffix(suffix); temp=Path(temporary)/('figure'+suffix)
                    fig.savefig(temp,dpi=250); os.replace(temp,path); paths[suffix[1:]]=str(path)
            write_json(destination.with_suffix('.figure.json'), dict(schema_version=1,
                experiment=plan['experiment'], data_origin=origin, gate_verified=False,
                gate_fidelity_measured=False, recorded_points=len(records), planned_points=len(plan['points']),
                complete=report['complete'], status=report['status'], panels=panels,
                missing_data='Only saved validated raw IQ is shown; no missing points are imputed.'))
            return dict(rendered=True, **paths, panels=panels)
        finally:
            plt.close(fig)
