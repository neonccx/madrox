"""Offline compiler for compatible SQ points in one native hardware transaction.

No service connection, task submission, lock manipulation or Registry write is
performed here. Active shared carriers must agree: the installed SDK does not
provide a verified analog IF passband from which to invent a carrier rebase.
Idle XY metadata can follow an active peer because it emits no XY waveform.
"""
# Set of physically unreachable DAC board names; devices routed through these
# boards are excluded from parking offsets during multi-qubit compilation.
import json
from copy import deepcopy
import math

from .backend_lqcs import _native_supports, _protect_native_readout, align_joint


class ParallelCompatibilityError(ValueError):
    """Points require separate transactions under the present hardware contract."""


def _patched_device(entry):
    q=entry['qubit']
    matches=[deepcopy(d) for d in entry['registry_snapshot'] if d.get('__name__')==q]
    if len(matches)!=1 or matches[0].get('_type')!='transmon':
        raise ValueError('one named transmon snapshot required for '+q)
    device=matches[0]
    for key,value in entry['point'].get('patches',{}).items():
        if '.' in key:
            parent,child=key.split('.')
            device[parent][child]=deepcopy(value)
        else:device[key]=deepcopy(value)
    for field in ('f10','f21','fread','fc','fc_read'):
        if field not in device:continue
        value=device[field]
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
            raise ValueError('finite frequency/carrier required: '+q+' '+field)
        if not 0.<value<20.:
            raise ValueError('frequency/carrier outside existing 0..20 GHz request contract: '+q+' '+field)
    return device


def resource_signature(entry,wiring):
    """Pure patched target resources for compatibility grouping; no SDK import."""
    device=_patched_device(entry);channels=device['channels'];carriers=[]
    active_xy=bool(entry['point'].get('spectroscopy') or
                   any(operation[0] for operation in entry['point'].get('operations',[])))
    for kind,carrier,frequency in (('xy','fc','f10'),('readin','fc_read','fread')):
        channel=channels.get(kind)
        if not channel or len(channel)!=2 or ' '.join(channel) not in wiring:
            raise ValueError('missing physical channel/wiring: '+entry['qubit']+' '+kind)
        carriers.append(dict(qubit=entry['qubit'],kind=kind,source=wiring[' '.join(channel)],
            field=carrier,carrier_ghz=device[carrier],frequency_ghz=device[frequency],
            if_ghz=device[frequency]-device[carrier],if_rebased=False,
            active_waveform=active_xy if kind=='xy' else True))
    if not channels.get('readout'):
        raise ValueError('missing readout ADC channel')
    return dict(qubit=entry['qubit'],active_xy=active_xy,channels=deepcopy(channels),carriers=carriers,
                adc=channels['readout'][0])


def _controls(point,device,offset=0.):
    from sequencer.sequence import Sequence,sq_operation
    native=Sequence();end=offset
    if point.get('spectroscopy',False):
        # Same Gaussian-area reference as lab.spectroscopy, without importing
        # that interactive module's process-global ``common`` dependency.
        sigma=device['PiGate']['length']/2/math.sqrt(8*math.log(2))
        amp=sigma*math.sqrt(2*math.pi)*device['PiGate']['amp']/1000.
        end=sq_operation.xy_flat_top_drive(native,device,start=offset,amp=amp,length=1000.,w=2.)
        sq_operation.z_gate(native,device,offset,device['PiGate']['zpa'],end-offset)
    else:
        for name,delay,amp,phase in point.get('operations',[]):
            if not math.isfinite(delay) or delay<0:raise ValueError('finite nonnegative route delay required')
            end+=delay
            if name:end=sq_operation.xy_gate(native,device,start=end,phase=phase,amp=amp,gate_name=name)
    if point.get('z_pulse'):
        pulse=point['z_pulse']
        sq_operation.z_gate(native,device,offset+pulse['start_ns'],pulse['amplitude'],pulse['length_ns'])
        end=max(end,offset+pulse['start_ns']+pulse['length_ns'])
    return native,float(end)


def compile_parallel_points(entries,wiring,*,frequency_plan=None,for_execution=False,evidence_root=None,live_context=None):
    """Return (Sequence, Registry, diagnostics) for 1-33 compatible SQ points.

    Each entry contains point, registry_snapshot and qubit. Points
    use legacy SQ patches/operations/spectroscopy/z_pulse semantics. Controls
    are right-aligned to a common logical end, preserving explicit T1 delays
    and short-route pulse/readout intervals, then share one guarded readout.
    Physical simultaneous quality remains unverified.
    ParallelCompatibilityError identifies conditions requiring serialization.
    """
    if not isinstance(entries,(list,tuple)) or not 1<=len(entries)<=33:
        raise ValueError('one to 33 distinct SQ entries required')
    qubits=[entry['qubit'] for entry in entries]
    if len(set(qubits))!=len(qubits):
        raise ParallelCompatibilityError('distinct route qubits required')
    signatures=[resource_signature(entry,wiring) for entry in entries]
    frequency_metadata=None;frequency_changes={}
    if frequency_plan is not None:
        from .xy_frequency_plan import validate_frequency_plan,apply_frequency_plan,check_execution_scope,FrequencyCoverageError
        frequency_metadata=validate_frequency_plan(frequency_plan,for_execution=for_execution,evidence_root=evidence_root,live_context=live_context)
        try:
            check_execution_scope(entries,wiring,frequency_metadata,_patched_device)
            entries,frequency_changes=apply_frequency_plan(entries,signatures,frequency_plan)
        except FrequencyCoverageError as exc:raise ParallelCompatibilityError(str(exc)) from exc
        signatures=[resource_signature(entry,wiring) for entry in entries]
        for signature in signatures:
            change=frequency_changes.get(signature['qubit'])
            if change:
                carrier=next(c for c in signature['carriers'] if c['kind']=='xy')
                carrier.update(if_rebased=change['requested_lo_ghz']!=change['applied_lo_ghz'],
                               requested_carrier_ghz=change['requested_lo_ghz'])
    devices={};amplifiers=None
    # DAC rail safety: skip devices whose channels reference broken boards so
    # their parking Z-offsets don't touch unreachable hardware (innovation
    # frame design preserved; only physically absent boards are filtered).
    broken_boards = compile_parallel_points.excluded_dac_boards
    for entry in entries:
        current={d['__name__']:d for d in entry['registry_snapshot'] if d.get('_type')=='impa'}
        if amplifiers is not None and current!=amplifiers:
            raise ParallelCompatibilityError('amplifier snapshot settings differ between routes')
        amplifiers=current
        for device in entry['registry_snapshot']:
            name=device['__name__']
            if broken_boards:
                ch=json.dumps(device.get('channels',{}),default=str)
                if any(bad in ch for bad in broken_boards):continue
            if name in devices and devices[name]!=device:
                raise ParallelCompatibilityError('incompatible shared device snapshot: '+name)
            devices[name]=deepcopy(device)
    for entry in entries:devices[entry['qubit']]=_patched_device(entry)

    xy_groups={};harmonizations=[]
    for signature in signatures:
        for carrier in signature['carriers']:
            if carrier['kind']=='xy':xy_groups.setdefault(carrier['source'],[]).append(carrier)
    for source,members in xy_groups.items():
        active=[carrier for carrier in members if carrier['active_waveform']]
        selected=(active or members)[0]['carrier_ghz']
        for carrier in members:
            if carrier['active_waveform']:continue
            previous=carrier['carrier_ghz']
            if not math.isclose(previous,selected,abs_tol=1e-12,rel_tol=0.):
                harmonizations.append(dict(qubit=carrier['qubit'],source=source,field='fc',
                    previous_carrier_ghz=previous,selected_carrier_ghz=selected,
                    reason='No active XY waveform; metadata follows active peer or first idle carrier',
                    analog_passband_verified=False,active_waveform_changed=False))
                devices[carrier['qubit']]['fc']=selected
                carrier.update(requested_carrier_ghz=previous,requested_if_ghz=carrier['if_ghz'],
                    carrier_ghz=selected,if_ghz=carrier['frequency_ghz']-selected,
                    inactive_carrier_harmonized=True)

    occupied={};adcs={};carrier_values={};carriers=[];demodulators=[]
    for signature in signatures:
        q=signature['qubit'];adc=signature['adc']
        device=devices[q]
        demod=float(device['fread']-device['fc_read'])
        for previous in demodulators:
            if previous['adc']==adc and math.isclose(previous['if_ghz'],demod,abs_tol=1e-9,rel_tol=0.):
                raise ParallelCompatibilityError('shared ADC demod frequencies coincide: '+q+' / '+previous['qubit'])
        demodulators.append(dict(qubit=q,adc=adc,rf_ghz=device['fread'],
            lo_ghz=device['fc_read'],if_ghz=demod,adc_start_ns=device['timing']['adc_start']))
        adcs.setdefault(adc,[]).append(q)
        for kind in ('xy','z','readin'):
            channel=signature['channels'].get(kind)
            if not channel:continue
            if len(channel)!=2:raise ValueError('invalid physical channel: '+q+' '+kind)
            for lane in channel[1]:
                physical=(channel[0],lane)
                previous=occupied.get(physical)
                if previous and previous[0]!=q and not (kind==previous[1]=='readin'):
                    raise ParallelCompatibilityError('physical route channel collision: '+q+' / '+previous[0])
                occupied[physical]=(q,kind)
        for carrier in signature['carriers']:
            key=(carrier['field'],carrier['source']);value=carrier['carrier_ghz']
            if key in carrier_values and not math.isclose(value,carrier_values[key],abs_tol=1e-12,rel_tol=0.):
                raise ParallelCompatibilityError('shared carrier differs; verified IF passband required before rebase: '+str(key))
            carrier_values[key]=value;carriers.append(carrier)
    # Also aligns amplifier LO/ADC metadata using the final selected carriers.
    # It must precede envelope construction: digital IF is baked into envelopes.
    try:
        devices=align_joint(devices,qubits,wiring)
    except ValueError as exc:
        raise ParallelCompatibilityError(str(exc)) from exc
    import sequencer
    from sequencer.sequence import Sequence
    from .lab.common import add_readout_sequence
    reg=sequencer.Registry([deepcopy(device) for device in devices.values()])
    seq=Sequence();groups=[];ends={}
    original_ends={entry['qubit']:_controls(entry['point'],reg[entry['qubit']])[1] for entry in entries}
    duration=max(original_ends.values(),default=0.)
    offsets={q:duration-end for q,end in original_ends.items()}
    for entry in entries:
        q=entry['qubit'];point=entry['point']
        native,end=_controls(point,reg[q],offsets[q])
        ends[q]=float(end)
        supports=_native_supports(native,devices)
        groups.append(dict(qubit=q,supports=supports))
        for channel,envelope in native.channels.items():seq.append(channel,envelope.build())
    append=lambda native,registry,start:add_readout_sequence(native,registry,qubits,start)
    start,end,contract=_protect_native_readout(seq,reg,devices,dict(duration_ns=duration),groups,append)
    diagnostics=dict(qubits=qubits,parallel_width=len(qubits),route_control_ends_ns=ends,
        route_offsets_ns=offsets,control_original_ends_ns=original_ends,
        readout_start_ns=start,readout_end_ns=end,readout_support_contract=contract,
        carriers=carriers,resource_signatures=signatures,
        readout_multiplex_groups=[dict(adc=adc,qubits=members) for adc,members in adcs.items()],
        readout_demodulators=demodulators,if_passband_policy='No IF rebase; conflicting shared carriers rejected',
        inactive_carrier_harmonizations=harmonizations,
        hardware_submitted=False,simultaneous_quality_verified=False)
    if frequency_metadata is not None:
        from .xy_frequency_plan import check_waveform_coverage,FrequencyCoverageError
        try:checks=check_waveform_coverage(seq,frequency_plan,frequency_changes)
        except FrequencyCoverageError as exc:raise ParallelCompatibilityError(str(exc)) from exc
        frequency_metadata.update(applied=frequency_changes,waveform_checks=checks)
        diagnostics['frequency_plan']=frequency_metadata
        diagnostics['if_passband_policy']='Explicit shared-LO plan; declared waveform coverage checked; physical qualification separate'
    return seq,reg,diagnostics


# Default: no boards excluded. Set at runtime by the runner.
compile_parallel_points.excluded_dac_boards = set()
