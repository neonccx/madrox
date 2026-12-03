"""Source-bound context comparison of measured nominal 0/1 references."""
from functools import lru_cache
from pathlib import Path
from . import lab_pipeline as p


@lru_cache(maxsize=512)
def _read(path):return p.read(Path(path))


def _readout_signature(request, diagnostic):
    # Atomic 0/1 windows repeat each participant; compare unique identities.
    participants = sorted({(m['qubit'], m['run']) for m in request['members']})
    readout = sorted((c['qubit'], c['source'], c['carrier_ghz'], c['frequency_ghz'])
                     for c in diagnostic['carriers'] if c['field'] == 'fc_read')
    return participants, sorted(diagnostic['qubits']), readout, request['shots']


def _signal_context(run, plan, reference_signatures):
    active = None
    checked = 0
    issues = []
    unverified = False
    for index, point in enumerate(plan['points']):
        role = point['role']
        if role == 'reference_0':
            active = None
            continue
        if role == 'reference_1':
            active = reference_signatures.get(index)
            continue
        if active is None:
            unverified = True
            issues.append(dict(index=index, reason='no_complete_preceding_reference_pair'))
            continue
        try:
            meta = p.read(run / f'{index:05d}.point.json')
            transaction = Path(meta['parallel_transaction'])
            request = _read(str(transaction / 'request.json'))
            actual = _readout_signature(request, request['compiled_diagnostics'])
        except (OSError, KeyError, ValueError, TypeError):
            unverified = True
            issues.append(dict(index=index, reason='missing_or_invalid_signal_receipt'))
            continue
        checked += 1
        if actual != active:
            issues.append(dict(index=index, transaction=str(transaction),
                               reason='signal_readout_context_differs_from_reference'))
    has_signals = any(point['role'] not in {'reference_0', 'reference_1'}
                      for point in plan['points'])
    status = ('not_applicable' if not has_signals else 'unverified' if unverified
              else 'mismatched' if issues else 'matched')
    return dict(signal_context_status=status, signal_context_checked_points=checked,
                signal_context_issue_count=len(issues), signal_context_issues=issues[:24])


def reference_context(run,plan):
    run=Path(run);pairs=[];reference_signatures={};declared_pair=False
    for i,point in enumerate(plan['points'][:-1]):
        other=plan['points'][i+1]
        if (point['role'],other['role'])!=('reference_0','reference_1'):continue
        declared_pair=True
        files=[run/f'{k:05d}.point.json' for k in (i,i+1)]
        if not all(f.exists() for f in files):continue
        meta=[p.read(f) for f in files];tx=[Path(m['parallel_transaction']) for m in meta]
        req=[_read(str(t/'request.json')) for t in tx];diag=[r['compiled_diagnostics'] for r in req]
        atomic=(tx[0]==tx[1] and diag[0].get('native_readout_windows_per_target')==2
            and diag[0].get('reference_context_matched') is True)
        def signature(r,d,role):
            identities=[];roles=[]
            for m in r['members']:
                if 'window_index' in m:continue
                original=_read(str(Path(m['run'])/'request.json'))['points'][m['index']]
                identities.append((m['qubit'],m['run']));roles.append(original['role']==role)
            readout=sorted((c['qubit'],c['source'],c['carrier_ghz'],c['frequency_ghz']) for c in d['carriers'] if c['field']=='fc_read')
            return sorted(identities),readout,r['shots'],all(roles)
        a=signature(req[0],diag[0],'reference_0');b=signature(req[1],diag[1],'reference_1')
        matched=atomic or (a[:3]==b[:3] and a[3] and b[3])
        if matched:
            reference_signatures[i+1] = _readout_signature(req[0], diag[0])
        los=[[c['carrier_ghz'] for c in d['carriers'] if c['field']=='fc_read' and c['qubit']==plan['qubit']][0] for d in diag]
        pairs.append(dict(indices=[i,i+1],transactions=list(map(str,tx)),matched=matched,atomic=atomic,
            readout_lo_ghz=los,participant_counts=[len(d['qubits']) for d in diag]))
    if not pairs and not declared_pair:
        return dict(status='not_applicable',pairs=[],physical_quality_verified=False)
    signal = _signal_context(run, plan, reference_signatures)
    pairs_matched = bool(pairs) and all(r['matched'] for r in pairs)
    matched = pairs_matched and signal['signal_context_status'] in {'matched', 'not_applicable'}
    return dict(status='matched_declared_context' if matched else 'mismatched_reference_context',matched=matched,
        pairs=pairs,reference_pairs_matched=pairs_matched,**signal,physical_quality_verified=False,
        scope='Declared 0/1 pair and signal participant/readout carrier/RF/shot identities; no claim of physical stability or ideal preparation')


def annotate_analysis(analysis,context,tool):
    analysis['reference_context']=context
    if context.get('matched') is not False:return
    analysis['reference_usable_for_work']=False
    analysis['reference_context_warning']='Reference pair or signal readout context differs or is unverified; population/gate acceptance cannot use this evidence'
    if 'acceptance' in analysis:
        from copy import deepcopy
        analysis['numeric_acceptance']=deepcopy(analysis.get('acceptance',{}))
        analysis.setdefault('acceptance',{})['passed']=False
    if 'working_decision' in analysis:
        analysis['working_decision']['can_continue_with_existing_parameters']=False
    if tool=='sq.iqraw':
        analysis['initial_optimization']=dict(permitted=False,reason='mismatched_reference_context')
