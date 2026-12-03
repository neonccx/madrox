"""Current-session binary IQ diagnostics, with preparation-balanced holdout.

These classifiers neither update Registry nor replace saved acquisition records.
Validated same-batch classifiers can reclassify raw populations in analysis only.
"""
import hashlib
from pathlib import Path

import numpy as np


# Same numerical reference checks as the existing SQ IQ diagnostics; these are
# reported checks, not a SPAM-free fidelity or a CZ acceptance rule.
REFERENCE_THRESHOLDS = dict(f0=.8, f1=.8, assignment=.9, visibility=.8, snr=1.8)


def fresh_binary_readout(plan, records, directory):
    result = dict(status='needs_review', readout_separated=False, held_out=False,
        correction_applied=False, preparation_independently_verified=False,
        source='Current pair.iqraw raw files; last IQ window; nominal preparation labels.',
        evaluation='First half of EACH reference trains; second half alone evaluates. Both partner states have equal weight.',
        uncertainty_scope='Same-acquisition chronological holdout, not a fresh independent experiment or SPAM-free readout fidelity.',
        per_qubit={}, joint={}, diagnostic_thresholds=dict(REFERENCE_THRESHOLDS))
    try:
        if directory is None: raise ValueError('Raw IQ directory required for fresh binary diagnostics')
        qs = plan['qubits']; labels = ['00', '01', '10', '11']
        if len(qs) != 2 or len(set(qs)) != 2: raise ValueError('Two distinct qubits required')
        if len(records) != 4 or len(plan['points']) != 4: raise ValueError('All four complete binary references required')
        shots = plan['shots']
        if type(shots) is not int or shots < 128: raise ValueError('At least 128 aligned shots per reference required')
        base = Path(directory).resolve(); references = {}; sources = []
        for index, (point, record) in enumerate(zip(plan['points'], records)):
            c = point['coordinates']; label = c.get('prepared_bits')
            if c.get('role') != 'reference' or label not in labels or label in references or record.get('index', index) != index:
                raise ValueError('Exactly one aligned reference per 00/01/10/11 preparation required')
            raw_path = (base/record['raw']).resolve()
            if not raw_path.is_relative_to(base) or raw_path.suffix != '.npz': raise ValueError('Raw IQ path outside session')
            digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            if digest != record.get('sha256'): raise ValueError('Raw IQ checksum missing or mismatched')
            with np.load(raw_path, allow_pickle=False) as archive:
                arrays = [np.asarray(archive[q], dtype=float) for q in qs]
            if any(a.ndim != 3 or a.shape[0] != shots or a.shape[1] < 1 or a.shape[2] != 2 or
                   not np.isfinite(a).all() for a in arrays) or arrays[0].shape != arrays[1].shape:
                raise ValueError('Binary IQ shot/window/shape alignment invalid')
            references[label] = {q: a[:, -1, :] for q, a in zip(qs, arrays)}
            sources.append(dict(prepared_bits=label, raw_file=raw_path.relative_to(base).as_posix(), sha256=digest))
        if set(references) != set(labels): raise ValueError('All four binary preparations required')
        half = shots//2; predictions = {label: [] for label in labels}
        for k, q in enumerate(qs):
            train = [np.concatenate([references[label][q][:half] for label in labels if int(label[k]) == state])
                     for state in (0, 1)]
            test = [np.concatenate([references[label][q][half:] for label in labels if int(label[k]) == state])
                    for state in (0, 1)]
            means = [a.mean(axis=0) for a in train]
            residual = np.concatenate([a-mean for a, mean in zip(train, means)])
            covariance = residual.T@residual/(len(residual)-2)
            scale = float(np.trace(covariance)/2)
            if not np.isfinite(scale) or scale <= 0: raise ValueError(q+': degenerate training covariance')
            shrinkage = .05
            regularized = (1-shrinkage)*covariance+shrinkage*scale*np.eye(2)
            axis = np.linalg.solve(regularized, means[1]-means[0])
            norm = float(np.linalg.norm(axis))
            if not np.isfinite(norm) or norm <= 0: raise ValueError(q+': degenerate training centroids')
            axis /= norm; threshold = float((means[0]+means[1])@axis/2)
            p0, p1 = [a@axis for a in test]
            f0 = float(np.mean(p0 <= threshold)); f1 = float(np.mean(p1 > threshold))
            denominator = float(p0.var(ddof=1)+p1.var(ddof=1))
            snr = float(abs(p1.mean()-p0.mean())/np.sqrt(denominator)) if denominator > 0 else 0.
            metrics = dict(f0=f0, f1=f1, assignment=(f0+f1)/2, visibility=f0+f1-1, snr=snr)
            checks = {name: metrics[name] >= cutoff for name, cutoff in REFERENCE_THRESHOLDS.items()}
            result['per_qubit'][q] = dict(metrics, diagnostic_checks=checks,
                train_shots_per_state=[len(a) for a in train], test_shots_per_state=[len(a) for a in test],
                train_shots_by_preparation={label: half for label in labels},
                test_shots_by_preparation={label: shots-half for label in labels},
                classifier=dict(model='regularized_lda', axis=axis.tolist(), threshold=threshold,
                    window=-1,features=['I','Q'],units='platform IQ',
                    decision_rule='bit 1 iff dot(last-window IQ, axis) > threshold; otherwise bit 0',
                    training_centroids=[m.tolist() for m in means], pooled_training_covariance=covariance.tolist(),
                    regularized_training_covariance=regularized.tolist(), isotropic_shrinkage=shrinkage))
            for label in labels:
                predictions[label].append((references[label][q][half:]@axis > threshold).astype(int))
        counts = [np.bincount(2*predictions[label][0]+predictions[label][1], minlength=4) for label in labels]
        matrix = np.asarray(counts, float)/(shots-half)
        condition = float(np.linalg.cond(matrix)) if np.linalg.matrix_rank(matrix) == 4 else None
        result['joint'] = dict(labels=labels, confusion_matrix=matrix.tolist(),
            counts=[a.tolist() for a in counts], test_shots_per_preparation=shots-half,
            mean_nominal_assignment=float(np.diag(matrix).mean()), worst_state_assignment=float(np.diag(matrix).min()),
            condition_number=condition, axes='rows = nominal preparation; columns = fresh classified outcome',
            shot_alignment='Both qubits use the same held-out shot indices within each native reference task.')
        separated = all(all(v['diagnostic_checks'].values()) for v in result['per_qubit'].values()) and condition is not None and condition < 100
        result.update(status='characterized' if separated else 'needs_review', readout_separated=bool(separated),held_out=True,
            raw_sources=sources, split=dict(train_range=[0, half], test_range=[half, shots], range_end_exclusive=True),
            reason='Reference diagnostics satisfy reported checks; human review and other physical prerequisites remain.' if separated else
                   'Fresh held-out references fail one or more reported diagnostics; inspect preparation, readout and drift.')
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        result.update(status='needs_review', readout_separated=False, reason=str(exc), analysis_error=True)
    return result


def fresh_binary_populations(plan, records, directory):
    """Return diagnostic classifiers and fresh aligned populations, without writes.

    Only the first four nominal preparations train. All signal shots are scored
    with those fixed classifiers; reference quality is evaluated on holdout only.
    Assignment error/SPAM correction is deliberately not applied.
    """
    reference_plan = dict(plan, points=plan['points'][:4])
    fresh = fresh_binary_readout(reference_plan, records[:4], directory)
    fresh.update(source='First four same-batch raw references; nominal 00/01/10/11; last IQ window.',
                 applied_to_analysis_only=False)
    if not fresh['readout_separated']:
        return fresh, None
    try:
        base=Path(directory).resolve();qs=plan['qubits'];shots=plan['shots'];populations=[]
        labels=['00','01','10','11']
        for index,record in enumerate(records):
            if type(record.get('index',index)) is not int or record.get('index',index)!=index:
                raise ValueError('Fresh populations require ordered native records')
            path=(base/record['raw']).resolve()
            if not path.is_relative_to(base) or path.suffix!='.npz':
                raise ValueError('Fresh population raw IQ path outside session')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record.get('sha256'):
                raise ValueError('Fresh population raw IQ checksum missing or mismatched')
            with np.load(path,allow_pickle=False) as archive:
                arrays=[np.asarray(archive[q],float) for q in qs]
            if (any(a.ndim!=3 or a.shape[0]!=shots or a.shape[1]<1 or a.shape[2]!=2 or
                    not np.isfinite(a).all() for a in arrays) or arrays[0].shape!=arrays[1].shape):
                raise ValueError('Fresh population IQ shot/window/shape alignment invalid')
            bits=[]
            for q,array in zip(qs,arrays):
                classifier=fresh['per_qubit'][q]['classifier']
                bits.append((array[:,-1,:]@np.asarray(classifier['axis'])>classifier['threshold']).astype(int))
            counts=np.bincount(2*bits[0]+bits[1],minlength=4)
            populations.append(dict(qubit_order=list(qs),shots=shots,window=-1,
                counts={label:int(n) for label,n in zip(labels,counts)},
                probabilities={label:float(n/shots) for label,n in zip(labels,counts)},
                shot_alignment='Same native task and aligned shot index; current-batch reference classifier.'))
        fresh['applied_to_analysis_only']=True
        return fresh,populations
    except (OSError,ValueError,KeyError,TypeError) as exc:
        fresh.update(status='needs_review',population_analysis_error=str(exc))
        return fresh,None
