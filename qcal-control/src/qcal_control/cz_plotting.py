"""Physical-coordinate CZ diagnostics; no inferred or decorative observations.

PNG is the monitor preview; SVG/PDF retain editable vector text. The adjacent
figure manifest records coverage and missing cells for reuse in manuscript work.
Nominal binary populations are deliberately not labelled leakage or fidelity.
"""
from collections import defaultdict
from pathlib import Path
import math
import os
import tempfile

import numpy as np

from .analysis import fit_phase
from .storage import write_json

BLUE, GOLD, TEAL, PURPLE = '#3973a6', '#c59242', '#31887d', '#8572a4'
COLORS = [BLUE, GOLD, TEAL, PURPLE, '#8b929b', '#ba786c']


def _rows(plan, records):
    rows = []
    seen = set()
    for ordinal, record in enumerate(records):
        index = record.get('index', ordinal)
        if not isinstance(index, int) or index < 0 or index >= len(plan['points']) or index in seen:
            raise ValueError('invalid or duplicate recorded point index')
        seen.add(index)
        rows.append(dict(**plan['points'][index]['coordinates'], **record.get('analysis', {}),
                         _raw=record.get('raw')))
    return rows


def _prob(row, bits):
    value = row.get('joint', {}).get('probabilities', {}).get(bits)
    return float(value) if value is not None else float('nan')


def _p1(row, qubit):
    value = row.get('marginals', {}).get(qubit)
    return float(value) if value is not None else float('nan')


def _finite(value):
    return isinstance(value, (int, float, np.number)) and math.isfinite(value)


def _groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in fields)].append(row)
    return list(groups.items())


def _facet_title(key, fields):
    labels = {'duration_ns': 't (ns)', 'repetitions': 'repeats', 'prepared_bits': 'prep', 'target': 'target'}
    return ', '.join(('CZ pulse' if v else 'No CZ') if f == 'cz_enabled' else f'{labels.get(f, f)}={v}'
                     for f, v in zip(fields, key) if v is not None)


def _mesh(ax, rows, xkey, ykey, value, title, xlabel, ylabel, colorbar, manifest, annotate=False):
    valid = [r for r in rows if _finite(r.get(xkey)) and _finite(r.get(ykey)) and _finite(value(r))]
    xs = sorted({float(r[xkey]) for r in rows if _finite(r.get(xkey))})
    ys = sorted({float(r[ykey]) for r in rows if _finite(r.get(ykey))})
    if not valid:
        ax.text(.5, .5, 'No usable observations', ha='center', va='center', transform=ax.transAxes)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        manifest.append(dict(kind='heatmap', xlabel=xlabel, ylabel=ylabel, sample_count=0,
                             missing_cells=len(xs)*len(ys)))
        return
    # Repeated observations are averaged explicitly; unobserved cells stay masked.
    cells = defaultdict(list)
    for r in valid: cells[(float(r[xkey]), float(r[ykey]))].append(value(r))
    z = np.ma.masked_all((len(ys), len(xs)))
    for (x, y), values in cells.items(): z[ys.index(y), xs.index(x)] = np.mean(values)
    def edges(axis):
        a = np.asarray(axis)
        if len(a) == 1:
            width = max(abs(float(a[0]))*.05, .001)
            return [a[0]-width, a[0]+width]
        mids = (a[:-1]+a[1:])/2
        return np.r_[a[0]-(mids[0]-a[0]), mids, a[-1]+(a[-1]-mids[-1])]
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('cividis').with_extremes(bad='#edf0f2')
    image = ax.pcolormesh(edges(xs), edges(ys), z, shading='flat', cmap=cmap, vmin=0, vmax=1,
                          edgecolors='white', linewidth=.45, rasterized=True)
    ax.figure.colorbar(image, ax=ax, label=colorbar, fraction=.045, pad=.04)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title.rstrip(' |'))
    if annotate and len(xs)*len(ys)<=25:
        for (x,y),values in cells.items():
            mean=float(np.mean(values))
            ax.text(x,y,f'{mean:.3f}',ha='center',va='center',fontsize=9,
                    color='white' if mean<.5 else '#172733')
    if len(xs) < 8: ax.set_xticks(xs)
    if len(ys) < 8: ax.set_yticks(ys)
    missing = len(xs)*len(ys)-len(cells)
    if missing:
        ax.set_title(title.rstrip(' |')+f'\n{missing} unmeasured cell(s): grey')
    manifest.append(dict(kind='heatmap', xlabel=xlabel, ylabel=ylabel, sample_count=len(valid),
                         unique_cells=len(cells), missing_cells=missing,
                         aggregation='arithmetic mean only for repeated identical coordinates'))


def _ramsey(ax, groups, target, manifest, title='Conditional Ramsey'):
    fitted = total = 0
    for i, (label, rows) in enumerate(groups):
        observations = sorted((r['analysis_phase_rad'], _p1(r, target), r.get('shots',
                              r.get('joint', {}).get('shots', 0))) for r in rows
                              if _finite(r.get('analysis_phase_rad')) and _finite(_p1(r, target)))
        if not observations: continue
        x, y, n = map(np.asarray, zip(*observations)); total += len(x)
        error = np.sqrt(np.clip(y*(1-y), 0, 1)/np.maximum(n, 1))
        ax.errorbar(np.degrees(x), y, yerr=error, fmt='o', ms=3.8, lw=.8,
                    color=COLORS[i % len(COLORS)], label=label, capsize=1.5)
        try:
            fit = fit_phase(x, y, shots=float(np.min(n)) if np.min(n) > 0 else None)
            if fit['identifiable']:
                grid = np.linspace(float(min(x)), float(max(x)), 240)
                ax.plot(np.degrees(grid), fit['offset']+.5*fit['visibility']*np.cos(grid+fit['phase_rad']),
                        color=COLORS[i % len(COLORS)], lw=1.3)
                fitted += 1
        except ValueError:
            pass
    ax.set(title=title, xlabel='Analysis phase (deg)', ylabel=f'Nominal P(1), {target}', ylim=(-.05, 1.05))
    if total: ax.legend(fontsize=8)
    else: ax.text(.5, .5, 'No usable phase observations', transform=ax.transAxes, ha='center')
    manifest.append(dict(kind='ramsey', xlabel='Analysis phase (deg)', ylabel=f'Nominal P(1), {target}',
                         sample_count=total, fitted_series=fitted, error_bars='binomial standard error (1 SE)'))


def _iq(ax, rows, qubit, directory, manifest, classifier=None, registry_classifier=None):
    total = 0
    for i, row in enumerate(rows):
        raw = row.get('_raw')
        if not raw: continue
        path = (Path(directory)/raw).resolve()
        if not path.is_relative_to(Path(directory).resolve()): raise ValueError('raw path outside session')
        with np.load(path, allow_pickle=False) as data:
            if qubit not in data: continue
            values = np.asarray(data[qubit], float)
        if values.ndim != 3 or values.shape[-1] != 2: continue
        iq = values[:, -1, :]
        ax.scatter(iq[:, 0], iq[:, 1], s=4, alpha=.35, linewidths=0,
                   color=COLORS[i % len(COLORS)], rasterized=True,
                   label='Prep '+str(row.get('prepared_bits', '?')))
        total += len(iq)
    ax.set(title=f'{qubit}: raw nominal reference IQ (all shots)', xlabel='I (platform units)', ylabel='Q (platform units)')
    ax.set_aspect('equal', adjustable='datalim')
    boundaries=[]
    if total:
        xlim,ylim=ax.get_xlim(),ax.get_ylim()
        for model,label,color,linestyle in ((classifier,'Fresh LDA (first-half training)','#243746','-'),
                                           (registry_classifier,'Saved Registry discriminator','#8b929b','--')):
            if not isinstance(model,dict):continue
            axis=np.asarray(model.get('axis',[]),float);threshold=model.get('threshold')
            if axis.shape!=(2,) or not np.isfinite(axis).all() or not _finite(threshold):continue
            if abs(axis[1])>1e-12:
                x=np.asarray(xlim);ax.plot(x,(threshold-axis[0]*x)/axis[1],color=color,ls=linestyle,lw=1.1,label=label,
                                         scalex=False,scaley=False)
            elif abs(axis[0])>1e-12:
                ax.plot([threshold/axis[0]]*2,ylim,color=color,ls=linestyle,lw=1.1,label=label,scalex=False,scaley=False)
            boundaries.append(label)
    if total: ax.legend(markerscale=2, fontsize=8)
    else: ax.text(.5, .5, 'Raw IQ unavailable', transform=ax.transAxes, ha='center')
    manifest.append(dict(kind='iq', sample_count=total, xlabel='I (platform units)', ylabel='Q (platform units)',
                         classifier_boundaries=boundaries,scatter_source='All recorded reference shots; colours identify nominal preparation'))


def _registry_projection(value):
    """Express the existing native centre-projection rule as bit1: IQ.axis > t."""
    if not isinstance(value,dict):return None
    try:
        c0=np.asarray(value['center0'],float);c1=np.asarray(value['center1'],float)
        t=float(value['threshold']);difference=c1-c0;norm=float(np.linalg.norm(difference))
        if c0.shape!=(2,) or c1.shape!=(2,) or not np.isfinite([*c0,*c1,t,norm]).all() or norm<=0:return None
        axis=difference/norm
        return dict(axis=axis.tolist(),threshold=float(c1@axis-t*norm))
    except (KeyError,TypeError,ValueError):return None


def _readout_matrix(ax, matrix, labels, title, manifest, add_colorbar=False, reason=''):
    values=np.asarray(matrix,float) if matrix else np.full((len(labels),len(labels)),np.nan)
    if values.shape!=(len(labels),len(labels)):values=np.full((len(labels),len(labels)),np.nan)
    import matplotlib.pyplot as plt
    cmap=plt.get_cmap('cividis').with_extremes(bad='#edf0f2')
    image=ax.pcolormesh(np.arange(len(labels)+1),np.arange(len(labels)+1),np.ma.masked_invalid(values),
                       cmap=cmap,vmin=0,vmax=1,edgecolors='white',linewidth=.8,rasterized=True)
    ax.set(xticks=np.arange(len(labels))+.5,yticks=np.arange(len(labels))+.5,
           xticklabels=labels,yticklabels=labels,xlabel='Classified outcome',ylabel='Nominal preparation',title=title)
    ax.invert_yaxis()
    for (i,j),v in np.ndenumerate(values):
        if np.isfinite(v):ax.text(j+.5,i+.5,f'{v:.3f}',ha='center',va='center',fontsize=8,color='white' if v<.35 else '#243746')
    if not np.isfinite(values).any():
        ax.text(.5,.5,'Fresh estimate unavailable\n'+reason,ha='center',va='center',wrap=True,
                transform=ax.transAxes,fontsize=8)
    if add_colorbar:
        ax.figure.colorbar(image,ax=[a for a in ax.figure.axes if not a.get_label().startswith('<colorbar')],
                           label='Matrix probability',fraction=.025,pad=.025)
    manifest.append(dict(kind='reference_matrix',sample_count=int(np.isfinite(values).all(axis=1).sum()),
                         classifier_source=title,missing_rows=int((~np.isfinite(values).all(axis=1)).sum()),
                         xlabel='Classified outcome',ylabel='Nominal preparation'))


def _coherence(rows, target):
    fields = ('amplitude', 'gate_z_amplitude', 'duration_ns', 'repetitions', 'prepared_bits', 'target', 'cz_enabled')
    out = []
    for _, group in _groups(rows, fields):
        axes = {}
        for r in group:
            phase = r.get('analysis_phase_rad')
            if not _finite(phase): continue
            k = int(round(float(phase)/(np.pi/2))) % 4
            if abs(np.angle(np.exp(1j*(phase-k*np.pi/2)))) > 1e-5: continue
            axes.setdefault(k, []).append(_p1(r, r.get('target', target)))
        if set(axes) == {0, 1, 2, 3}:
            p = {k: np.mean(v) for k, v in axes.items()}
            out.append(dict(group[0], coherence=float(np.hypot(p[0]-p[2], p[1]-p[3]))))
    return out


def _line(ax, rows, xkey, qubits, value, title, ylabel, manifest):
    total = 0
    for i, q in enumerate(qubits):
        pairs = sorted((float(r[xkey]), value(r, q)) for r in rows
                       if _finite(r.get(xkey)) and _finite(value(r, q)))
        if not pairs: continue
        x, y = zip(*pairs); total += len(x)
        ax.plot(x, y, 'o', ms=4, color=COLORS[i % len(COLORS)], label=q)
    label = {'repetitions': 'CZ repetitions', 'duration_ns': 'Duration (ns)',
             'circuit_depth': 'Circuit depth'}.get(xkey, xkey)
    ax.set(title=title, xlabel=label, ylabel=ylabel)
    if total: ax.legend(fontsize=8)
    else: ax.text(.5, .5, 'Required measured observations unavailable', ha='center', transform=ax.transAxes)
    manifest.append(dict(kind='observations', xlabel=label, ylabel=ylabel, sample_count=total))


def _leakage(ax, rows, xkey, title, manifest):
    """Use analyser-provided Wilson limits; never create intervals from plug-in SE."""
    _line(ax, rows, xkey, ['pair'], lambda r, q: r.get('nominal_leakage', float('nan')),
          title, 'Nominal P(any |2>)', manifest)
    intervals = []
    for row in rows:
        x = row.get(xkey); p = row.get('nominal_leakage')
        lower = row.get('nominal_leakage_lower95'); upper = row.get('nominal_leakage_upper95')
        if not all(_finite(v) for v in (x, p, lower, upper)): continue
        if not 0 <= p <= 1 or not -1e-12 <= lower <= p+1e-12 or not p-1e-12 <= upper <= 1+1e-12:
            continue
        # Clamp only roundoff at the binomial endpoints, preserving the supplied limits.
        lower = max(0., min(float(p), float(lower)))
        upper = min(1., max(float(p), float(upper)))
        item = dict(coordinate=float(x), probability=float(p), lower95=lower, upper95=upper)
        if 'qutrit_shots' in row: item['shots'] = row['qutrit_shots']
        intervals.append(item)
    if intervals:
        intervals.sort(key=lambda item: item['coordinate'])
        x = [item['coordinate'] for item in intervals]
        y = np.asarray([item['probability'] for item in intervals])
        errors = np.array([[item['probability']-item['lower95'] for item in intervals],
                           [item['upper95']-item['probability'] for item in intervals]])
        ax.errorbar(x, y, yerr=errors, fmt='none', ecolor=BLUE, elinewidth=1., capsize=3)
    missing = manifest[-1]['sample_count']-len(intervals)
    annotation = 'Wilson 95% intervals' if intervals else '95% intervals unavailable'
    if missing: annotation += f'; {missing} point(s) without interval'
    ax.set_title(title+'\n'+annotation)
    manifest[-1].update(kind='three_state_leakage', intervals_drawn=len(intervals),
        points_without_interval=missing, intervals=intervals,
        error_bars='Wilson 95% binomial intervals supplied by analyser; exclude readout/SPAM uncertainty'
                   if intervals else 'No confidence interval supplied; observations only')


def render(plan, records, destination, directory):
    """Render recorded points on their experimental axes, returning artifact paths.

    No records produces no file. An incomplete run is labelled and retains blank
    grid cells. A plot is diagnostic evidence, never a gate acceptance decision.
    """
    if plan['experiment']=='pair.cz_irb':
        from .cz_irb import render as render_irb
        return render_irb(plan,records,destination,directory)
    if plan['experiment']=='pair.coherence':
        from .coherence import render as render_coherence
        return render_coherence(plan,records,destination,directory)
    if plan['experiment']=='pair.pi01_rabi':
        from .cz_pi01 import render as render_pi01
        return render_pi01(plan,records,destination,directory)
    if plan['experiment'] in ('pair.pi21_rabi','pair.pi21_verify'):
        from .cz_pi21 import render as render_pi21
        return render_pi21(plan,records,destination,directory)
    if plan['experiment']=='pair.phase_verify':
        from .cz_phase_verify import render as render_phase
        return render_phase(plan,records,destination,directory)
    from .cz_prerequisite_plans import EXPERIMENTS as prerequisite_experiments
    if plan['experiment'] in prerequisite_experiments:
        from .cz_prerequisite_plotting import render as render_prerequisite
        return render_prerequisite(plan,records,destination,directory)
    if not records: return dict(rendered=False, reason='No acquired observations')
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'qcal-cz-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = _rows(plan, records)
    from .analysis import summarize
    report = summarize(plan, records, directory=directory)
    for row, analyzed in zip(rows, report.get('rows', [])): row.update(analyzed)
    signals = [r for r in rows if r.get('role') not in ('reference', 'qutrit_reference')]
    refs = [r for r in rows if r.get('role') in ('reference', 'qutrit_reference')]
    experiment = plan['experiment']; qs = plan['qubits']; panels = []
    low = plan.get('scan', {}).get('low_qubit')
    if low is None:
        designated = {r.get('low_qubit') for r in rows if r.get('low_qubit') in qs}
        if len(designated) == 1: low = designated.pop()
    jobs = []
    if experiment == 'pair.iqraw':
        fresh=report.get('metrics',{}).get('fresh_readout',{})
        snapshot_path=Path(directory)/'snapshot.json'
        snapshot={}
        if snapshot_path.resolve().is_relative_to(Path(directory).resolve()):
            try:
                from .storage import read_json
                snapshot=read_json(snapshot_path)
            except (OSError,ValueError):pass
        for q in qs:
            classifier=fresh.get('per_qubit',{}).get(q,{}).get('classifier')
            registry=_registry_projection(snapshot.get('devices',{}).get(q,{}).get('discriminator'))
            jobs.append(lambda ax,q=q,c=classifier,r=registry:_iq(ax,refs or rows,q,directory,panels,c,r))
        labels=['00','01','10','11']
        original={r.get('prepared_bits'):r.get('joint',{}).get('probabilities',{}) for r in refs}
        old_matrix=[[original[label].get(b,float('nan')) if label in original else float('nan') for b in labels]
                    for label in labels]
        jobs.append(lambda ax:_readout_matrix(ax,fresh.get('joint',{}).get('confusion_matrix'),labels,
            'Fresh LDA\nheld-out second half only',panels,reason=fresh.get('reason','')))
        jobs.append(lambda ax:_readout_matrix(ax,old_matrix,labels,'Saved Registry\nall recorded shots',panels,add_colorbar=True))
    elif experiment in ('pair.qutrit_iq', 'pair.qutrit_iqraw'):
        for q in qs:
            jobs.append(lambda ax, q=q: _iq(ax, refs or rows, q, directory, panels))
    elif experiment in ('pair.cz_diabatic_map', 'pair.cz_coarse', 'pair.swap', 'pair.cz_tomography'):
        diabatic = experiment in ('pair.cz_diabatic_map', 'pair.cz_tomography')
        map_duration_axis=(experiment=='pair.cz_diabatic_map' and
            (len({p['coordinates'].get('duration_ns') for p in plan['points'] if p['coordinates'].get('role')=='signal'})>1
             or len({p['coordinates'].get('gate_z_amplitude') for p in plan['points'] if p['coordinates'].get('role')=='signal'})<=1))
        ykey = 'gate_z_amplitude' if diabatic else 'duration_ns'
        ylabel = 'Qubit gate-Z amplitude (platform units)' if diabatic else 'Duration (ns)'
        xlabel = 'Coupler amplitude (platform units)'
        fields = ('duration_ns', 'repetitions', 'prepared_bits') if diabatic else ('prepared_bits',)
        if map_duration_axis:
            ykey='duration_ns';ylabel='Duration (ns)'
            fields=('gate_z_amplitude','repetitions','prepared_bits')
        if experiment == 'pair.cz_tomography': fields += ('target', 'cz_enabled')
        acquired = {r.get('index', i) for i, r in enumerate(records)}
        grid_rows = signals+[dict(p['coordinates']) for i, p in enumerate(plan['points'])
                             if i not in acquired and p['coordinates'].get('role') == 'signal']
        for key, group in _groups(grid_rows, fields):
            facet = _facet_title(key, fields)
            if map_duration_axis:
                facet=facet.replace('gate_z_amplitude=','Gate-Z=')
            if experiment == 'pair.cz_tomography':
                coherent = _coherence(group, qs[-1])
                jobs.append(lambda ax, g=coherent, f=facet: _mesh(ax, g, 'amplitude', ykey,
                    lambda r: r['coherence'], 'Four-axis coherence | '+f, xlabel, ylabel, '2 |rho01|', panels))
            else:
                population = ('10', '01') if experiment == 'pair.swap' else ('11',)
                for bits in population:
                    jobs.append(lambda ax, g=group, b=bits, f=facet: _mesh(ax, g, 'amplitude', ykey,
                        lambda r: _prob(r, b), f'Nominal P({b}) | '+f, xlabel, ylabel, f'P({b})', panels,
                        annotate=map_duration_axis))
                if experiment != 'pair.swap':
                    jobs.append(lambda ax, g=group, f=facet: _mesh(ax, g, 'amplitude', ykey,
                        lambda r: 1-_p1(r, low), (f'{low}: binary P(0) proxy | ' if low else
                        'Low-frequency qubit not designated | ')+f,
                        xlabel, ylabel, 'Binary P(0) proxy', panels,annotate=map_duration_axis))
    elif experiment in ('pair.cz_phase','pair.cz_validate'):
        from .cz_plans import PHASE_ZERO_PROTOCOL
        has_zero=plan.get('scan',{}).get('phase_reference_protocol')==PHASE_ZERO_PROTOCOL or any(r.get('role')=='phase_zero_reference' for r in signals)
        enabled_values=(True,False,'zero') if has_zero else (True,False) if any(r.get('cz_enabled') is False for r in signals) else (True,)
        for q in (qs if experiment=='pair.cz_validate' else [qs[-1]]):
            for enabled in enabled_values:
                def selected(row):
                    if row.get('target') != q:return False
                    if enabled=='zero':return row.get('role')=='phase_zero_reference'
                    return row.get('role')=='signal' and row.get('cz_enabled',True) is enabled
                groups=[(f'Control |{c}>',[r for r in signals if selected(r) and r.get('control_state')==c]) for c in (0,1)]
                title='Zero-slot: effective wrapper kappa' if enabled=='zero' else 'CZ on: raw conditioned phase' if enabled else 'Matched CZ off: idle-slot phase'
                if experiment=='pair.cz_validate':title=q+' | '+title
                if len(enabled_values)==1:title+=' (no matched reference)'
                jobs.append(lambda ax,g=groups,q=q,t=title:_ramsey(ax,g,q,panels,t))
    elif experiment == 'phase.verify':
        groups = [(f'Axis {np.degrees(key[0]):.0f} deg', g) for key, g in _groups(signals, ('analysis_phase_rad',))]
        # Reuse Ramsey plotting with the actual swept virtual-Z angle.
        groups = [(label, [dict(r, analysis_phase_rad=r['angle_rad']) for r in group]) for label, group in groups]
        def virtual(ax):
            _ramsey(ax, groups, qs[0], panels, 'Virtual-Z response')
            ax.set_xlabel('Virtual-Z angle (deg)'); panels[-1]['xlabel'] = 'Virtual-Z angle (deg)'
        jobs.append(virtual)
    elif experiment == 'pair.cz_local_phase':
        for q in qs:
            groups = [('Zero-slot reference' if plan.get('scan',{}).get('phase_reference_protocol')=='matched_gate_zero_off_v2' else 'No CZ pulse (equal-T idle)', [r for r in signals if r.get('target') == q and r.get('cz_enabled') is False]),
                      ('CZ pulse', [r for r in signals if r.get('target') == q and r.get('cz_enabled') is True])]
            jobs.append(lambda ax, q=q, g=groups: _ramsey(ax, g, q, panels, q+': local phase'))
    elif experiment in ('pair.cz_echo', 'pair.zz'):
        field = 'cycles' if experiment == 'pair.cz_echo' else 'delay_ns'
        groups = _groups(signals, (field,))
        if experiment == 'pair.cz_echo':
            fringe_groups = [(f'{key[0]} cycles ({2*key[0]} CZ)', g) for key, g in groups]
            jobs.append(lambda ax: _ramsey(ax, fringe_groups, qs[-1], panels, 'Echo: each cycle = 2 CZ + 4 X'))
        else:
            for key, group in groups:
                fringe_groups = [(f'Control |{c}>', [r for r in group if r.get('control_state') == c]) for c in (0, 1)]
                jobs.append(lambda ax, g=fringe_groups, t=key[0]: _ramsey(ax, g, qs[-1], panels, f'Idle ZZ: delay {t:g} ns'))
    elif experiment == 'pair.cz_leakage':
        measured = any(r.get('qutrit_probabilities') for r in signals)
        xkey = next((k for k in ('repetitions', 'duration_ns', 'amplitude') if any(k in r for r in signals)), 'repetitions')
        if measured:
            for key, group in _groups(signals, ('prepared_bits',)):
                qualifier = 'held-out references separated' if report.get('leakage_measured') else 'readout separation unvalidated'
                jobs.append(lambda ax, g=group, f=key[0]: _leakage(ax, g, xkey,
                    f'Prep {f}: three-state classification ({qualifier})', panels))
        else:
            jobs.append(lambda ax: _line(ax, signals, xkey, [low] if low else [], lambda r, q: 1-_p1(r, q),
                'Qutrit leakage unavailable: binary proxy only', 'Binary P(0) proxy', panels))
    elif experiment == 'pair.cz_xeb':
        def xeb(ax):
            estimates = report.get('metrics', {}).get('xeb_by_depth', [])
            count = len(estimates)
            for row in estimates:
                ax.errorbar(row['circuit_depth'], row['xeb'], yerr=row.get('xeb_se'),
                            fmt='o', ms=4, color=BLUE, capsize=2)
            ax.set(xlabel='Circuit depth', ylabel='Normalized XEB score', title='Circuit-level XEB; gate fidelity requires a validated model')
            if not count: ax.text(.5, .5, 'Ideal probabilities / circuit results unavailable', ha='center', transform=ax.transAxes)
            panels.append(dict(kind='xeb', sample_count=count, xlabel='Circuit depth', ylabel='Normalized XEB score',
                               estimates=estimates, error_bars='cluster standard error over random circuits, not shots'))
        jobs.append(xeb)
    else:
        raise ValueError('no physical-coordinate CZ plot for '+experiment)
    if not jobs: return dict(rendered=False, reason='No usable recorded experiment groups')
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    columns = min(2, len(jobs)); nrows = math.ceil(len(jobs)/columns)
    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 9,
             'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
             'axes.linewidth': .7, 'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
             'axes.labelcolor': '#344252', 'xtick.color': '#526171', 'ytick.color': '#526171',
             'savefig.facecolor': 'white'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(nrows, columns, figsize=(5.8*columns, 4*nrows+1.1), squeeze=False,
                                 layout='constrained')
        try:
            for job, ax in zip(jobs, axes.flat): job(ax)
            for ax in list(axes.flat)[len(jobs):]: ax.set_visible(False)
            origin = plan.get('data_origin', 'unspecified')
            prefix = 'SYNTHETIC TEST DATA | ' if 'synthetic' in str(origin).lower() or origin == 'test' else ''
            fig.suptitle(prefix+experiment+' | '+' / '.join(qs), fontsize=12, fontweight='bold')
            coverage = f'{len(records)}/{len(plan["points"])} acquired points'
            if len(records) != len(plan['points']): coverage = 'PARTIAL ACQUISITION | '+coverage
            fig.supxlabel(coverage+'\nNominal readout includes SPAM; return/phase/proxy is not gate-fidelity validation.',
                          fontsize=8, color='#526171')
            fig.canvas.draw()
            geometry = [dict(panel=i, bounds_inches=[float(v) for v in ax.get_window_extent().transformed(
                        fig.dpi_scale_trans.inverted()).bounds]) for i, ax in enumerate(axes.flat) if ax.get_visible()]
            paths = {}
            for suffix in ('.png', '.svg', '.pdf'):
                path = destination.with_suffix(suffix)
                fig.savefig(path, dpi=300)
                paths[suffix[1:]] = str(path)
            manifest = dict(schema_version=1, experiment=experiment, data_origin=origin,
                recorded_points=len(records), planned_points=len(plan['points']),
                reference_points=len(refs), signal_points=len(signals), panels=panels,
                layout=geometry, gate_verified=False,
                phase_reference_protocol=plan.get('scan',{}).get('phase_reference_protocol'),
                phase_scope=('gate_slot_total' if plan.get('scan',{}).get('phase_reference_protocol')=='matched_gate_zero_off_v2' else 'relative_idle') if experiment in ('pair.cz_phase','pair.cz_local_phase','pair.cz_validate') else None,
                zero_reference_points=sum(r.get('role')=='phase_zero_reference' for r in rows),
                missing_data='No interpolation; unobserved grid cells are masked grey.',
                measured_leakage=bool(report.get('leakage_measured')))
            write_json(destination.with_suffix('.figure.json'), manifest)
            return dict(rendered=True, **paths, panels=panels)
        finally:
            plt.close(fig)
