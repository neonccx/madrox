"""Fixed per-source readout LO for a declared calibration frequency envelope."""
from copy import deepcopy
import math
from .parallel_sq import resource_signature,ParallelCompatibilityError
from .calibration_carriers import calibration_compiler
from .reference_pairs import compile_reference_pairs


def stable_readout_compiler(native,scope,*,readout_los,max_if_ghz=.4):
    pinned=dict(readout_los)
    if not pinned or not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<v<20 for v in pinned.values()):
        raise ValueError('Explicit finite per-source readout carriers required')
    def pinned_native(entries,wiring):
        changed=deepcopy(entries)
        for e in changed:
            c=next(c for c in resource_signature(e,wiring)['carriers'] if c['field']=='fc_read')
            if c['source'] not in pinned:raise ValueError('Missing declared readout source')
            lo=pinned[c['source']]
            if abs(c['frequency_ghz']-lo)>=max_if_ghz:raise ParallelCompatibilityError('Readout RF exceeds fixed carrier IF envelope')
            e['point'].setdefault('patches',{})['fc_read']=lo
        if all(e.get('reference_pair') for e in changed):return compile_reference_pairs(changed,wiring)
        if any(e.get('reference_pair') for e in changed):raise ParallelCompatibilityError('Atomic references cannot mix with signal frames')
        return native(changed,wiring)
    base=calibration_compiler(pinned_native,scope,max_if_ghz=max_if_ghz)
    def compile_group(entries,wiring):
        changed=deepcopy(entries)
        if all(e.get('reference_pair') for e in changed):
            # Group according to the driven reference, so its unrepresentable
            # RF span is rejected before either reference is submitted.
            for e in changed:e['point']=deepcopy(e['reference_pair'][1])
        seq,reg,diag=base(changed,wiring)
        for c in diag['calibration_carriers']['members']:
            if c['field']=='fc_read':
                c['applied_lo_ghz']=pinned[c['source']];c['digital_if_ghz']=c['requested_rf_ghz']-c['applied_lo_ghz']
        diag['fixed_readout_carriers']=dict(sources=pinned,matched_reference_context=True,physical_quality_verified=False)
        return seq,reg,diag
    return compile_group
