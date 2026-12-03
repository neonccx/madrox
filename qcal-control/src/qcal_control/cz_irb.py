"""Two-qubit Clifford IRB, Magesan et al. PRL 109, 080505, equations 2/4/5.

No laboratory imports. Fits are estimates under stationary, weakly gate-dependent
noise, not a certificate of leakage-free operation or an accepted CZ profile.
"""
from copy import deepcopy
from functools import lru_cache
import math
import warnings
import numpy as np
from .gates import CZPulse, lower_operations, rxy, rz
from .cz_waveforms import NATIVE_CZ_REVISION

EXPERIMENT = 'pair.cz_irb'
PROTOCOL = 'two-qubit-full-clifford-irb-v1'


def unitary_key(u):
    """Remove global phase; round only for the finite Clifford lookup."""
    flat = np.asarray(u, complex).ravel()
    pivot = flat[np.flatnonzero(abs(flat) > 1e-7)[0]]
    normalized = flat / (pivot / abs(pivot))
    values = np.column_stack((normalized.real, normalized.imag)).round(7)
    values[abs(values) < 1e-7] = 0
    return tuple(values.ravel())


@lru_cache(maxsize=1)
def clifford_group():
    """Enumerate all 11520 Cliffords with deterministic short generator words.

    Uniform integer sampling of this complete table is uniform group sampling;
    random primitive words alone would not implement the Clifford twirl.
    """
    generators = []
    for q in (0, 1):
        for phase in (0., math.pi / 2, math.pi, -math.pi / 2):
            u = rxy(math.pi / 2, phase)
            generators.append((np.kron(u, np.eye(2)) if q == 0 else np.kron(np.eye(2), u),
                               ('xy', q, phase)))
        for angle in (math.pi / 2, -math.pi / 2):
            u = rz(angle)
            generators.append((np.kron(u, np.eye(2)) if q == 0 else np.kron(np.eye(2), u),
                               ('vz', q, angle)))
    generators.append((np.diag([1., 1., 1., -1.]).astype(complex), ('cz',)))
    matrices = [np.eye(4, dtype=complex)]
    words = [()]
    lookup = {unitary_key(matrices[0]): 0}
    index = 0
    while index < len(matrices):
        for g, (matrix, _) in enumerate(generators):
            u = matrix @ matrices[index]
            key = unitary_key(u)
            if key not in lookup:
                lookup[key] = len(matrices)
                matrices.append(u)
                words.append(words[index] + (g,))
                if len(matrices) > 11520:
                    raise ValueError('Clifford enumeration exceeded the two-qubit group')
        index += 1
    if len(matrices) != 11520:
        raise ValueError('Incomplete two-qubit Clifford enumeration')
    return tuple(matrices), tuple(words), lookup, tuple(generators)


def build(experiment, qubits, scan, devices, shots=256, cz=None):
    if experiment != EXPERIMENT:
        raise ValueError('unknown IRB experiment')
    qs = list(qubits)
    if len(qs) != 2 or len(set(qs)) != 2 or not set(qs) <= devices.keys():
        raise ValueError('two distinct known targets required')
    if not isinstance(scan, dict) or set(scan) != {'lengths', 'sequences', 'seed'}:
        raise ValueError('IRB requires only lengths, sequences and seed')
    lengths, count, seed = scan['lengths'], scan['sequences'], scan['seed']
    if (not isinstance(lengths, list) or len(lengths) < 5 or len(set(lengths)) != len(lengths)
            or lengths != sorted(lengths) or lengths[0] != 0
            or any(type(v) is not int or not 0 <= v <= 64 for v in lengths)):
        raise ValueError('zero control plus at least four distinct ascending positive lengths 1..64 required')
    if type(count) is not int or not 4 <= count <= 40 or 4 + 2 * len(lengths) * count > 512:
        raise ValueError('sequence/point budget exceeded')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be a uint32 integer')
    if type(shots) is not int or not 256 <= shots <= 1000:
        raise ValueError('shots must be 256..1000')
    pulse = CZPulse.from_dict(cz or {})
    if set(pulse.qubits) != set(qs) or not pulse.phase_compensation_verified:
        raise ValueError('matching CZ with characterized phase compensation required')
    pulse = pulse.to_dict()
    matrices, words, lookup, generators = clifford_group()
    rng = np.random.default_rng(seed)
    points = []

    def operations(word):
        ops = []
        for g in word:
            spec = generators[g][1]
            if spec[0] == 'xy':
                ops.append(dict(op='xy', qubit=qs[spec[1]], gate='PiHalf', phase_rad=spec[2]))
            elif spec[0] == 'vz':
                ops.append(dict(op='vz', qubit=qs[spec[1]], angle_rad=spec[2]))
            else:
                ops.append(dict(op='cz', pulse=deepcopy(pulse)))
        return ops

    def add(ops, **coordinates):
        ir = lower_operations(ops, {q: devices[q] for q in qs})
        if ir['duration_ns'] > 80000:
            raise ValueError('IRB sequence exceeds 80000 ns; reduce maximum length')
        points.append(dict(index=len(points), coordinates=coordinates, operations=ops))

    for bits in ('00', '01', '10', '11'):
        add([dict(op='xy', qubit=q, gate='PiGate', phase_rad=0.)
             for q, b in zip(qs, bits) if b == '1'], role='reference', prepared_bits=bits)
    # Nested sequences retain pairing at every length. Randomized block order and
    # alternating branch order reduce time/depth drift without changing the twirl.
    sampled = rng.integers(0, len(matrices), size=(count, max(lengths)))
    blocks = [(sequence, length) for sequence in range(count) for length in lengths]
    rng.shuffle(blocks)
    for block_index, (sequence, length) in enumerate(blocks):
        ids = [int(x) for x in sampled[sequence, :length]]
        for branch in (('reference', 'interleaved') if block_index % 2 == 0
                       else ('interleaved', 'reference')):
            u = np.eye(4, dtype=complex)
            word = ()
            for idx in ids:
                word += words[idx]
                u = matrices[idx] @ u
                if branch == 'interleaved':
                    word += (len(generators) - 1,)
                    u = generators[-1][0] @ u
            recovery = lookup[unitary_key(u.conj().T)]
            full_word = word + words[recovery]
            total = matrices[recovery] @ u
            if abs(abs(np.trace(total)) - 4) > 1e-7:
                raise ValueError('IRB full-unitary inverse check failed')
            ops = operations(full_word)
            add(ops, role='signal', branch=branch, sequence_id=sequence, length=length,
                clifford_ids=ids, recovery_clifford_id=recovery,
                target_cz_insertions=length if branch == 'interleaved' else 0,
                total_physical_cz=sum(o['op'] == 'cz' for o in ops),
                ideal_survival=1., ideal_inverse_verified=True)
    return dict(schema_version=1, experiment=EXPERIMENT, qubits=qs, shots=shots,
                scan=deepcopy(scan), cz=pulse, points=points, expected_points=len(points),
                total_shots=len(points) * shots, readout_levels=2,
                units=dict(phase='rad', time='ns', amplitude='platform amplitude'),
                compiler_revision=NATIVE_CZ_REVISION, protocol=PROTOCOL, gate_verified=False,
                clifford_group_size=11520, reference='https://arxiv.org/abs/1203.4550')


def _fit(lengths, values, shots, initial=None):
    from scipy.optimize import curve_fit, OptimizeWarning
    x, mean = np.asarray(lengths, float), np.mean(values, axis=0)
    n = len(values)
    error = np.maximum(np.std(values, axis=0, ddof=1) / np.sqrt(n),
                       np.sqrt(np.maximum(mean * (1 - mean), 1 / shots) / (shots * n)))
    if np.ptp(mean) < .02:
        raise ValueError('No identifiable survival decay (range below 0.02)')
    def model(x, a, p, b):
        return a * p**x + b
    fits = []
    starts = [initial] if initial is not None else [.2, .5, .8, .95, .995]
    for p0 in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', OptimizeWarning)
                params, covariance = curve_fit(model, x, mean, p0=[max(.03, min(.9, float(np.ptp(mean)))), p0, max(.01, min(.8, float(mean[-1])))],
                    sigma=error, absolute_sigma=True, bounds=([0., .00001, 0.], [1., .9999999, 1.]), maxfev=6000)
            residual = (model(x, *params) - mean) / error
            fits.append((float(residual @ residual), params, covariance))
        except (ValueError, RuntimeError, OptimizeWarning):
            continue
    if not fits:
        raise ValueError('Survival decay fit failed')
    chi2, params, covariance = min(fits, key=lambda v: v[0])
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    if not np.isfinite(covariance).all():
        raise ValueError('Nonfinite decay uncertainty')
    return dict(amplitude=float(params[0]), p=float(params[1]), offset=float(params[2]),
                p_se=float(se[1]), chi2=chi2, dof=len(x) - 3,
                reduced_chi2=chi2 / (len(x) - 3), mean=mean.tolist(), sem=error.tolist())


def estimate(lengths, reference, interleaved, shots, bootstrap=240, seed=52731, *, include_bootstrap=False):
    """Paired sequence bootstrap; Eq.5 systematic bound is separate from CI."""
    x = np.asarray(lengths, float)
    ref, inter = np.asarray(reference, float), np.asarray(interleaved, float)
    if (ref.shape != inter.shape or ref.ndim != 2 or ref.shape[1] != len(x)
            or ref.shape[0] < 4 or len(x) < 4 or not np.isfinite([ref, inter]).all()
            or np.any((ref < 0) | (ref > 1) | (inter < 0) | (inter > 1))):
        raise ValueError('Aligned finite paired survival arrays required')
    out = dict(estimate_available=False, fidelity_estimate=None, statistical_ci95=None,
               gate_verified=False, source='Magesan et al. PRL109,080505 (2012), Eqs2/4/5',
               estimator='1 - (3/4)*(1 - p_interleaved/p_reference)', dimension=4,
               assumptions=['Stationary Markovian noise and small average gate dependence',
                   'Same complete uniformly sampled two-qubit Clifford group in both branches',
                   'Single exponential decays are adequate; SPAM absorbed in independent A/B',
                   'Binary readout does not independently measure leakage; leakage can bias IRB'])
    # The empty m=0 sequence has no recovery pulses. Positive-length RB sequences
    # have a compiled recovery Clifford whose errors are absorbed in fitted A/B.
    # Keep zero as a SPAM control, never force that different circuit into A+B.
    positive = x > 0
    if np.count_nonzero(positive) < 4:
        raise ValueError('At least four positive lengths required for decay fitting')
    if np.any(x == 0):
        out['zero_length_spam_control'] = dict(reference_mean=float(ref[:, x == 0].mean()),
            interleaved_mean=float(inter[:, x == 0].mean()),
            included_in_decay_fit=False, reason='Empty zero-length circuit has no compiled recovery Clifford')
    x, ref, inter = x[positive], ref[:, positive], inter[:, positive]
    out['fit_lengths'] = x.tolist()
    out['analysis_revision'] = 'irb-fit-positive-lengths-v2'
    try:
        fr, fi = _fit(x, ref, shots), _fit(x, inter, shots)
        pr, pi = fr['p'], fi['p']
        ratio = pi / pr
        fidelity = 1 - .75 * (1 - ratio)
        out.update(reference_fit=fr, interleaved_fit=fi, decay_ratio=ratio,
                   unconstrained_fidelity_estimate=fidelity)
        systematic = min(.75 * (abs(pr - ratio) + 1 - pr),
                         2 * 15 * (1 - pr) / (pr * 16) + 4 * np.sqrt(1 - pr) * np.sqrt(15) / pr)
        out.update(systematic_bound_halfwidth=float(systematic),
                   systematic_interval_at_point_estimate=[max(0., fidelity - systematic), min(1., fidelity + systematic)])
        rng = np.random.default_rng(seed)
        samples = []
        decay_parameters = dict(reference=[], interleaved=[])
        for _ in range(bootstrap):
            indices = rng.integers(0, len(ref), len(ref))
            try:
                br = _fit(x, ref[indices], shots, initial=pr)
                bi = _fit(x, inter[indices], shots, initial=pi)
                samples.append(1 - .75 * (1 - bi['p'] / br['p']))
                if include_bootstrap:
                    for branch, fitted in [('reference', br), ('interleaved', bi)]:
                        decay_parameters[branch].append([fitted[k] for k in ('amplitude', 'p', 'offset')])
            except ValueError:
                pass
        out['bootstrap'] = dict(method='paired-sequence cluster bootstrap', requested=bootstrap,
                                successful=len(samples), seed=seed,
                                uncertainty_scope='Finite random sequences and sampling; excludes drift/model bias and classifier systematic errors')
        # Plot-only opt-in: default analysis/model/training payloads stay compact.
        if include_bootstrap:
            out['bootstrap_visualization'] = dict(sequence_count=len(ref),
                fidelity_samples=samples, decay_parameters=decay_parameters)
        issues = []
        for name, fit in [('reference', fr), ('interleaved', fi)]:
            if fit['amplitude'] < .03 or fit['p_se'] > .15:
                issues.append(name + ': weakly identifiable decay')
            if fit['reduced_chi2'] > 5:
                issues.append(name + ': single exponential lack of fit')
        if not 0 <= fidelity <= 1:
            issues.append('Decay ratio gives fidelity outside [0,1]; not clipped into a valid claim')
        if len(samples) < .8 * bootstrap:
            issues.append('Too many unsuccessful bootstrap fits')
        else:
            out['statistical_ci95'] = np.quantile(samples, [.025, .975]).tolist()
            if np.ptp(out['statistical_ci95']) > .25:
                issues.append('Very broad statistical confidence interval')
        out['diagnostic_issues'] = issues
        if not issues:
            out.update(estimate_available=True, fidelity_estimate=float(fidelity))
    except ValueError as exc:
        out['diagnostic_issues'] = [str(exc)]
    return out


def summarize(plan, records, directory=None, *, include_bootstrap=False):
    from .cz_readout import fresh_binary_populations
    out = dict(experiment=EXPERIMENT, protocol=PROTOCOL, qubits=plan['qubits'],
               completed_points=len(records), expected_points=len(plan['points']),
               complete=len(records) == len(plan['points']), gate_verified=False,
               gate_fidelity_measured=False, status='needs_review', rows=[])
    if directory is None or not out['complete']:
        out['reason'] = 'Complete source-bound raw IQ and same-batch references required'
        return out
    fresh, populations = fresh_binary_populations(plan, records, directory)
    out['fresh_readout'] = fresh
    if populations is None:
        out['reason'] = 'Current reference discrimination failed; no fidelity reported'
        return out
    lengths, count = plan['scan']['lengths'], plan['scan']['sequences']
    arrays = {name: np.full((count, len(lengths)), np.nan) for name in ('reference', 'interleaved')}
    for point, population in zip(plan['points'][4:], populations[4:]):
        c = point['coordinates']
        probability = population['probabilities']['00']
        out['rows'].append(dict(c, survival=probability, shots=population['shots']))
        arrays[c['branch']][c['sequence_id'], lengths.index(c['length'])] = probability
    out['irb'] = estimate(lengths, arrays['reference'], arrays['interleaved'], plan['shots'],
                          include_bootstrap=include_bootstrap)
    out.update(gate_fidelity_measured=out['irb']['estimate_available'],
               status='estimated' if out['irb']['estimate_available'] else 'needs_review',
               fidelity_scope='IRB model-based average CZ gate fidelity estimate; not a gate acceptance')
    return out


def render(plan, records, destination, directory):
    from pathlib import Path
    import textwrap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .storage import write_json
    report = summarize(plan, records, directory, include_bootstrap=True)
    fig, (ax, distribution) = plt.subplots(1, 2, figsize=(12.8, 6.2),
                                         gridspec_kw={'width_ratios': [1.15, 1]})
    fit = report.get('irb', {})
    lengths = np.asarray(fit.get('fit_lengths', plan['scan']['lengths']))
    draws = fit.get('bootstrap_visualization', {})
    bands = {}
    grid = np.linspace(min(lengths), max(lengths), 250) if len(lengths) else np.array([])
    for branch, color in [('reference', '#2679ae'), ('interleaved', '#d06737')]:
        f = fit.get(branch + '_fit')
        if f:
            ax.errorbar(lengths, f['mean'], yerr=f['sem'], fmt='o', label=branch, color=color, capsize=3)
            ax.plot(grid, f['amplitude'] * f['p']**grid + f['offset'], color=color)
            parameters = np.asarray(draws.get('decay_parameters', {}).get(branch, []))
            if len(parameters) >= 2 and fit.get('statistical_ci95') is not None:
                curves = parameters[:, 0, None] * parameters[:, 1, None]**grid + parameters[:, 2, None]
                low, high = np.quantile(curves, [.025, .975], axis=0)
                ax.fill_between(grid, low, high, color=color, alpha=.18)
                bands[branch] = dict(lengths=grid.tolist(), lower=low.tolist(), upper=high.tolist())
        else:
            rows = [r for r in report.get('rows', []) if r.get('branch') == branch]
            ax.scatter([r['length'] for r in rows], [r['survival'] for r in rows], label=branch, alpha=.3)
    ax.set(title='Reference and interleaved decay', xlabel='Random two-qubit Clifford count',
           ylabel='Measured P(00)', ylim=(-.03, 1.03))
    ax.legend(title='Points: mean +/- SEM\nShade: pointwise statistical 95% band', fontsize=9, title_fontsize=9)
    ax.grid(alpha=.15)

    samples = np.asarray(draws.get('fidelity_samples', []))
    ci = fit.get('statistical_ci95')
    point = fit.get('unconstrained_fidelity_estimate')
    if len(samples):
        distribution.hist(100 * samples, bins=min(25, max(6, int(np.sqrt(len(samples))))),
                          color='#8572a4', alpha=.8, edgecolor='white', label='Bootstrap draws')
        if ci is not None:
            distribution.axvspan(100*ci[0], 100*ci[1], color='#8572a4', alpha=.12, label='95% statistical interval')
            for endpoint in ci:
                distribution.axvline(100*endpoint, color='#695691', linestyle=':', linewidth=1.5)
        if point is not None:
            distribution.axvline(100*point, color='#172733', linewidth=1.8, label='Original point estimate')
        distribution.axvline(100, color='#ba786c', linestyle='--', label='Physical upper limit')
        label = f"{'Estimate' if fit.get('estimate_available') else 'Diagnostic point'}: {100*point:.2f}%" if point is not None else ''
        if ci is not None:
            label += f'\nStat. 95% interval: [{100*ci[0]:.2f}, {100*ci[1]:.2f}]%'
        distribution.text(.03, .97, label, transform=distribution.transAxes, va='top', fontsize=10,
                          bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
        distribution.margins(y=.32)
        distribution.legend(loc='upper right', bbox_to_anchor=(1, .77), fontsize=8)
    else:
        distribution.text(.5, .5, 'Bootstrap distribution unavailable\nNo reliable fidelity estimate',
                          transform=distribution.transAxes, ha='center', va='center')
    distribution.set(title='CZ fidelity: paired-sequence bootstrap',
                     xlabel='Unconstrained CZ fidelity estimate (%)', ylabel='Bootstrap sample count')
    distribution.grid(axis='y', alpha=.15)
    available = fit.get('estimate_available', False)
    status = 'Model-based estimate available' if available else 'Needs review: no reliable fidelity estimate'
    fig.suptitle('Two-qubit CZ interleaved randomized benchmarking\n'+status,
                 color='#172733' if available else '#a44d35', fontsize=13)
    bootstrap = fit.get('bootstrap', {})
    detail = (f"{draws.get('sequence_count', plan['scan'].get('sequences', '?'))} paired sequences; "
              f"{plan.get('shots', '?')} shots/point; "
              f"{bootstrap.get('successful', 0)}/{bootstrap.get('requested', 0)} bootstrap fits. "
              'Statistical intervals exclude drift/model/readout bias; draws are not clipped.')
    systematic = fit.get('systematic_bound_halfwidth')
    if systematic is not None:
        detail += f' Separate Eq.5 systematic bound half-width: {100*systematic:.2f} percentage points.'
    issues = fit.get('diagnostic_issues', []) or ([report['reason']] if report.get('reason') else [])
    if issues:
        detail += ' Review: ' + '; '.join(issues) + '.'
    detail += ' Binary readout does not resolve leakage; gate acceptance is separate.'
    fig.text(.5, .025, textwrap.fill(detail, 175), ha='center', va='bottom', fontsize=8)
    fig.tight_layout(rect=(0, .16, 1, .90))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    manifest = dict(protocol=PROTOCOL, plot_revision='irb-bootstrap-diagnostics-v1', analysis='analysis.json',
        raw_points=len(records), estimate_available=available, diagnostic_issues=issues,
        statistical_interval='paired-sequence bootstrap', bootstrap=bootstrap,
        systematic_bound_halfwidth=systematic, gate_verified=False,
        panels=[dict(kind='survival_decay', error_bars='SEM across random sequences',
                     band_scope='pointwise statistical 95% bootstrap interval', bands=bands),
                dict(kind='fidelity_distribution', sample_count=len(samples),
                     fidelity_samples=samples.tolist(), statistical_ci95=ci,
                     point_estimate=point, clipped=False)])
    write_json(destination.with_name('plot.figure.json'), manifest)
    return dict(rendered=True, png=str(destination), **manifest)
