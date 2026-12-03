"""Mean-IQ response for gate fits; never a population or readout certificate."""
import numpy as np


def mean_iq_response(refs, signals):
    groups = [np.asarray(refs[k], dtype=float) for k in ('reference_0', 'reference_1')]
    if min(map(len, groups)) < 128 or not signals:
        return None
    means = [g.mean(axis=0) for g in groups]
    delta = means[1] - means[0]
    distance = float(np.linalg.norm(delta))
    if distance < 1e-12:
        return None
    axis = delta / distance
    standard_error = float(np.sqrt(sum(np.var(g @ axis, ddof=1) / len(g) for g in groups)))
    centroid_snr = distance / max(standard_error, 1e-12)
    half_deltas = [groups[1][part::2].mean(axis=0) - groups[0][part::2].mean(axis=0) for part in (0, 1)]
    orientation = float(np.dot(*half_deltas) / max(np.linalg.norm(half_deltas[0]) * np.linalg.norm(half_deltas[1]), 1e-12))
    # Shot overlap can coexist with a well-resolved averaged response. Reject a
    # noisy/unstable axis rather than pretending the references are populations.
    if centroid_snr < 5 or orientation < .9:
        return None
    projected = [np.asarray(iq)[:, 0, :] @ axis for _, iq in signals]
    values = np.array([(p.mean() - means[0] @ axis) / distance for p in projected])
    errors = np.array([np.std(p, ddof=1) / np.sqrt(len(p)) / distance for p in projected])
    metadata = dict(kind='normalized_mean_iq_projection', population_calibrated=False,
                    reference_centroid_snr=centroid_snr, reference_split_axis_cosine=orientation,
                    max_mean_standard_error=float(errors.max()),
                    normalization='reference centroid difference, not a calibrated 0/1 probability',
                    scope='Gate amplitude/rotation fits only; final IQ and lifetime population gates unchanged')
    return values, errors, metadata
