"""Explicit calibration-only RF-preserving LO selection within a declared IF band.

This does not qualify analog response. The live executor must still bind the
loaded correctors and build/check every complete SDK command before submission.
"""
from copy import deepcopy
import math
from .parallel_sq import ParallelCompatibilityError, resource_signature, _patched_device


def calibration_compiler(native, scope, *, max_if_ghz, fields=('fc','fc_read')):
    if isinstance(max_if_ghz,bool) or not isinstance(max_if_ghz,(int,float)) or not 0<max_if_ghz<.5:
        raise ValueError('Explicit first-Nyquist calibration IF budget required')
    fields=frozenset(fields)
    if not fields or fields-{'fc','fc_read'}:raise ValueError('Unknown calibration carrier fields')
    scope=frozenset(scope)
    def compile_group(entries,wiring):
        changed=deepcopy(entries);groups={};observations=[]
        for e in changed:
            if e['qubit'] not in scope:raise ValueError('Target outside calibration scope')
            d=_patched_device(e);sig=resource_signature(e,wiring)
            for c in sig['carriers']:
                if c['field'] not in fields:continue
                # Inactive drive metadata may follow active peers; it emits no tone.
                key=(c['field'],c['source'])
                groups.setdefault(key,[]).append((e,c,d))
        for (field,source),members in groups.items():
            active=[m for m in members if m[1]['active_waveform']]
            tones=[c['frequency_ghz'] for _,c,_ in active]
            if field=='fc':
                for entry,c,device in active:
                    if any(name and name.endswith('21') for name,_,_,_ in entry['point'].get('operations',[])):
                        tones.append(device['f21'])
            if tones and max(tones)-min(tones)>=2*max_if_ghz:
                raise ParallelCompatibilityError('RF span exceeds declared first-Nyquist calibration band: '+source)
            carrier=members[0][1]['carrier_ghz']
            if tones:
                center=(min(tones)+max(tones))/2
                # Retain an already requested LO when it covers the whole group.
                candidates={c['carrier_ghz'] for _,c,_ in active
                    if all(abs(f-c['carrier_ghz'])<max_if_ghz for f in tones)}
                if candidates:
                    carrier=min(candidates,key=lambda value:(abs(value-center),value))
                else:
                    carrier=center
                    # A singleton/rebased center must not become a DC drive.
                    if any(abs(f-carrier)<1e-6 for f in tones):
                        margin=max_if_ghz-max(abs(f-center) for f in tones)
                        carrier+=min(.05,margin/2)
            for entry,c,d in members:
                entry['point'].setdefault('patches',{})[field]=carrier
                observations.append(dict(qubit=entry['qubit'],source=source,field=field,
                    requested_rf_ghz=c['frequency_ghz'],requested_lo_ghz=c['carrier_ghz'],
                    applied_lo_ghz=carrier,digital_if_ghz=c['frequency_ghz']-carrier,
                    active_waveform=c['active_waveform']))
        sequence,registry,diagnostic=native(changed,wiring)
        diagnostic['calibration_carriers']=dict(members=observations,max_if_ghz=max_if_ghz,
            rf_preserved=True,nominal_anharmonicity_preserved=True,
            physical_quality_verified=False,scope='calibration candidates; exact SDK command admission required')
        return sequence,registry,diagnostic
    return compile_group
