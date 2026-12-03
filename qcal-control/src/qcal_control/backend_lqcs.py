"""Native LQCS boundary. Importing this module does not connect or emit pulses."""
from copy import deepcopy
import math
from .gates import finite

READOUT_SUPPORT_REVISION = 'native-readout-support-v1'
READOUT_SUPPORT_MARGIN_NS = 16.


def _native_supports(sequence, devices):
    """Finite native envelope bounds translated by saved DAC timing offsets."""
    supports=[]
    for (name,channel),native in sequence.channels.items():
        field='readin' if channel=='read' else channel
        delay=finite(devices[name].get('timing',{}).get(field,0.),name+' timing.'+field+' delay')
        env=native.build()
        start=finite(env.start(),'native support start');end=finite(env.end(),'native support end')
        if end<start:raise ValueError('invalid native envelope support')
        supports.append(dict(device=name,channel=channel,logical_start_ns=start,logical_end_ns=end,
            registered_delay_ns=delay,start_ns=start+delay,end_ns=end+delay))
    return supports


def _protect_native_readout(sequence, registry, devices, ir, control_groups, append_readout):
    from sequencer.sequence import Sequence
    controls=[support for group in control_groups for support in group['supports']]
    actual_end=max((s['end_ns'] for s in controls),default=0.)
    # Keep one anchor for matched scans with the same IR end and device context.
    # Inactive zero-amplitude controls retain their declared pulse slots.
    registered_delays=[finite(device.get('timing',{}).get(ch,0.),name+' timing.'+ch+' delay')
        for name,device in devices.items() for ch in ('xy','z') if ch in device.get('channels',{})]
    end_bound=max(actual_end,ir['duration_ns']+max([0.]+registered_delays))
    anchor=ir['duration_ns'];readout_supports=[]
    for _ in range(4):
        trial=Sequence();append_readout(trial,registry,anchor)
        readout_supports=_native_supports(trial,devices)
        if not readout_supports:
            # Offline SDK unit tests may intentionally omit acquisition channels.
            # Such a preview carries no verified readout-isolation claim.
            read_end=append_readout(sequence,registry,anchor)
            return anchor,float(read_end),dict(revision=READOUT_SUPPORT_REVISION,support_verified=False,
                margin_ns=READOUT_SUPPORT_MARGIN_NS,control_end_ns=actual_end,control_end_bound_ns=end_bound,
                earliest_readout_ns=None,minimum_gap_ns=None,control_groups=control_groups,readout_supports=[],
                scope='Finite native envelopes plus registered timing; calibration/analog response is not measured.')
        earliest=min(s['start_ns'] for s in readout_supports)
        missing=end_bound+READOUT_SUPPORT_MARGIN_NS-earliest
        if missing<=1e-7:break
        # Native measurement anchors are quantized internally. Advancing in
        # whole 8 ns clocks makes the trial and final envelopes deterministic.
        anchor=math.ceil((anchor+missing)/8.)*8.
    else:
        raise ValueError('cannot isolate native readout support from control support')
    read_end=append_readout(sequence,registry,anchor)
    return anchor,float(read_end),dict(revision=READOUT_SUPPORT_REVISION,support_verified=True,
        margin_ns=READOUT_SUPPORT_MARGIN_NS,control_end_ns=actual_end,control_end_bound_ns=end_bound,
        earliest_readout_ns=earliest,minimum_gap_ns=earliest-end_bound,control_groups=control_groups,
        readout_supports=readout_supports,
        scope='Finite native envelopes plus registered timing; calibration/analog response is not measured.')


def preflight(devices, qubits, wiring, coupler=None):
    errors=[];groups={}
    for q in qubits:
        d=devices.get(q,{})
        if d.get('_type')!='transmon':errors.append(q+': not a transmon');continue
        ch=d.get('channels',{})
        for kind,field in (('xy','fc'),('readin','fc_read'),('readout','adc_start')):
            c=ch.get(kind)
            if not isinstance(c,(list,tuple)) or not c:
                errors.append(q+': missing '+kind+' channel');continue
            source=c[0] if kind=='readout' else wiring.get(' '.join(c))
            if source is None:errors.append(q+': missing LO wiring for '+kind);continue
            try:value=finite(d.get('timing',{}).get(field) if kind=='readout' else d.get(field),q+' '+field)
            except ValueError as e:errors.append(str(e));continue
            key=(field,str(source))
            if key in groups and not math.isclose(value,groups[key],abs_tol=1e-9,rel_tol=0):
                errors.append(q+': incompatible shared '+field+'; explicit joint LO/ADC plan required')
            groups[key]=value
    if coupler:
        c=devices.get(coupler,{})
        if c.get('_type')!='coupler' or not c.get('channels',{}).get('z'):
            errors.append('missing physical coupler Z channel')
        if set(c.get('qc_swap',{}))!=set(qubits):
            errors.append('coupler qc_swap topology does not match requested pair')
    return dict(ready=not errors,errors=errors,qubits=list(qubits),coupler=coupler,
                registry_modified=False)


def _hardware_groups(d,wiring):
    ch=d.get('channels',{})
    for kind,field in (('xy','fc'),('readin','fc_read'),('readout','adc_start')):
        c=ch.get(kind)
        if c:
            source=c[0] if kind=='readout' else wiring.get(' '.join(c))
            if source is not None:yield field,str(source)


def align_joint(devices,qubits,wiring,coupler=None):
    check=preflight(devices,qubits,wiring,coupler)
    if not check['ready']:raise ValueError('; '.join(check['errors']))
    result=deepcopy(devices);settings={}
    for q in qubits:
        d=result[q]
        for field,source in _hardware_groups(d,wiring):
            settings[(field,source)]=d['timing'][field] if field=='adc_start' else d[field]
    for d in result.values():
        for field,source in _hardware_groups(d,wiring):
            if (field,source) in settings:
                if field=='adc_start':d.setdefault('timing',{})[field]=settings[(field,source)]
                else:d[field]=settings[(field,source)]
    return result


def native_requests(ir):
    """SDK Gaussian tail support is reserved within each declared gate slot."""
    requests=[]
    for event in ir['events']:
        if event['op'] in ('xy','z','probe_xy'):requests.append(dict(event));continue
        d=event['pulse'];edge=d['edge_ns']
        operation=dict(operation_index=event['operation_index']) if 'operation_index' in event else {}
        flat=d['duration_ns']-6*edge
        if flat<=0 and (not d.get('waveform') or d['qubit_z']):raise ValueError('CZ total support must exceed six edge widths')
        if d.get('waveform'):
            from .cz_waveforms import ripple_spec
            requests.append(dict(op='ripple_z',device=d['coupler'],**ripple_spec(d,event['start_ns']),**operation))
        else:
            requests.append(dict(op='z',device=d['coupler'],start_ns=event['start_ns']+2*edge,
                amplitude=d['amplitude'],length_ns=flat,edge_ns=edge,**operation))
        for q,z in d['qubit_z'].items():
            requests.append(dict(op='z',device=q,start_ns=event['start_ns']+2*edge,amplitude=z['amplitude'],length_ns=flat,edge_ns=edge,**operation))
    return requests


class LQCSBackend:
    def __init__(self,project_root,interface):
        from pathlib import Path
        self.root=Path(project_root).resolve();self.interface=deepcopy(interface)
    def _common(self):
        from .lab import common
        return common
    def connect(self):
        common=self._common();common.connect()
        import ray
        namespace=ray.get_runtime_context().namespace
        names=[a['name'] for a in ray.util.list_named_actors(all_namespaces=True) if a['namespace']==namespace]
        required=self.interface.get('required_actors',['Hardware Manager','DataVault','LQ Board Server','Uwave Server'])
        missing=sorted(set(required)-set(names))
        if missing:raise ValueError('LQCS services missing in namespace '+namespace+': '+', '.join(missing))
        # Query the exact named handle, not a historical actor with the same name.
        # The installed Ray state client works without its optional dashboard.
        from ray._private.state import actors as actor_info
        states={}
        for name in required:
            try:
                handle=ray.get_actor(name,namespace=namespace)
                states[name]=actor_info(handle._actor_id.hex()).get('State','UNKNOWN')
            except Exception as exc:
                raise ValueError('Cannot verify LQCS service state: '+name+' ('+type(exc).__name__+')') from exc
        unready=[name+'='+state for name,state in states.items() if state!='ALIVE']
        if unready:raise ValueError('LQCS services not ALIVE: '+', '.join(unready))
        return dict(backend='lqcs',actors=names,actor_states=states,namespace=namespace,missing=missing,sample_path=self.interface['sample_path'])
    def sample(self):
        self.connect()
        from lqcs.utils.registry_wrapper2 import RegistryWrapper
        return RegistryWrapper(self.interface['sample_path'])
    def verify_analog_calibration(self,declaration):
        """Check an opt-in plan against one public, read-only HM snapshot."""
        from .analog_calibration import verify
        def read_system():
            import ray
            namespace=ray.get_runtime_context().namespace
            manager=ray.get_actor('Hardware Manager',namespace=namespace)
            return ray.get(manager.get_hardware_system.remote(),timeout=30)
        return verify(self.root,declaration,read_system)
    def discover(self, *, connected=False):
        from .storage import now
        if connected:
            from lqcs.utils.registry_wrapper2 import RegistryWrapper
            s = RegistryWrapper(self.interface['sample_path'])
        else:
            s = self.sample()
        from lqcs.utils.data_interface import get_registry
        srv=get_registry();srv.cd(self.interface['sample_path']);listing=srv.dir()
        names=sorted({n for group in listing for n in group if isinstance(n,str) and n != 'config'})
        devices={};pairs=[]
        for n in names:
            entry = s[n]
            if not hasattr(entry, 'copy'):
                continue
            d = entry.copy()
            if not isinstance(d,dict) or d.get('_type') not in ('transmon','coupler','impa'):continue
            devices[n]=dict(type=d['_type'],channels=d.get('channels',{}))
            if d['_type']=='coupler':
                qs=sorted(d.get('qc_swap',{}))
                pairs.append(dict(coupler=n,qubits=qs,topology_source='Registry qc_swap keys',
                    configured_pair=len(qs)==2,
                    hardware_verified=False,pulse_limits_configured=False))
        eligible=set(self.interface.get('enabled_qubits',[q for q,d in devices.items() if d['type']=='transmon']))
        for pair in pairs:
            pair['configured_pair'] = pair['configured_pair'] and all(
                devices.get(qubit, {}).get('type') == 'transmon' for qubit in pair['qubits']
            )
            pair['within_enabled_qubits']=pair['configured_pair'] and set(pair['qubits'])<=eligible
            pair['control_ready']=False
        counts=dict(registry_coupler_entries=len(pairs),configured_pairs=sum(p['configured_pair'] for p in pairs),
                    unconfigured_entries=sum(not p['configured_pair'] for p in pairs),
                    selected_qubits=len(eligible),pairs_within_selected=sum(p['within_enabled_qubits'] for p in pairs),
                    hardware_verified_pairs=0)
        return dict(backend='lqcs',sample_path=self.interface['sample_path'],queried_at=now(),counts=counts,
            active_config=list(s['config']),devices=devices,pairs=pairs,registry_modified=False)
    def snapshot(self,qubits,coupler=None):
        self.require_enabled_targets(qubits)
        s=self.sample();names={n for n in s['config'] if s[n].copy().get('_type')=='impa'}|set(qubits)
        if coupler:names.add(coupler)
        devices={n:deepcopy(s[n].copy())|{'__name__':n} for n in sorted(names)}
        wiring=self._common().load_wiring()
        devices=align_joint(devices,qubits,wiring,coupler)
        return devices,wiring
    def compile_point(self,point,devices,wiring,qubits,coupler=None):
        import sequencer
        from sequencer.sequence import Sequence,sq_operation
        from .gates import lower_operations
        check=preflight(devices,qubits,wiring,coupler)
        if not check['ready']:raise ValueError('; '.join(check['errors']))
        ir=lower_operations(point['operations'],{q:devices[q] for q in qubits})
        reg=sequencer.Registry([deepcopy(d) for d in devices.values()]);seq=Sequence()
        groups={}
        requests=native_requests(ir)
        for index,request in enumerate(requests):
            operation=request.get('operation_index',index)
            native=groups.setdefault(operation,Sequence())
            if request['op']=='probe_xy':
                # A separate local device copy preserves f10 and the calibrated
                # preparation gates while changing the independent f21 probe.
                dev=deepcopy(devices[request['qubit']])
                dev['f21']=request['frequency_hz']/1e9
                dev['PiGate21']=dict(alpha=0.,amp=request['amplitude'],length=request['length_ns'],zpa=0.)
                end=sq_operation.xy_21_gate(native,dev,start=request['start_ns'],phase=request['phase_rad'])
                expected=request['start_ns']+request['length_ns']
            elif request['op']=='xy':
                if request['gate'] in ('PiGate21','PiHalf21'):
                    end=sq_operation.xy_21_gate(native,reg[request['qubit']],start=request['start_ns'],
                        phase=request['phase_rad'],half=request['gate']=='PiHalf21')
                else:
                    amplitude_args={'amp':request['amp']} if 'amp' in request else {}
                    end=sq_operation.xy_gate(native,reg[request['qubit']],start=request['start_ns'],
                        phase=request['phase_rad'],gate_name=request['gate'],**amplitude_args)
                expected=request['start_ns']+float(devices[request['qubit']][request['gate']]['length'])
            elif request['op']=='ripple_z':
                from .cz_waveforms import append_native
                end=append_native(native,reg[request['device']],request)
                expected=request['end_ns']
            else:
                end=sq_operation.z_gate(native,reg[request['device']],start=request['start_ns'],
                    amp=request['amplitude'],length=request['length_ns'],w=request['edge_ns'] or None)
                expected=request['start_ns']+request['length_ns']+2*request['edge_ns']
            if not math.isclose(end,expected,abs_tol=1e-7):
                raise ValueError('native pulse duration differs from validated plan')
        control_groups=[];previous_end=None
        for operation,native in groups.items():
            supports=_native_supports(native,devices)
            if supports:
                start=min(s['start_ns'] for s in supports);end=max(s['end_ns'] for s in supports)
                if previous_end is not None and start<previous_end+READOUT_SUPPORT_MARGIN_NS-1e-7:
                    raise ValueError('registered timing closes control operation support guard')
                previous_end=end
                control_groups.append(dict(operation_index=operation,supports=supports,start_ns=start,end_ns=end))
            for channel,envelope in native.channels.items():seq.append(channel,envelope.build())
        common=self._common()
        append_readout=lambda native,registry,start:common.add_readout_sequence(native,registry,list(qubits),start)
        read_start,read_end,contract=_protect_native_readout(seq,reg,devices,ir,control_groups,append_readout)
        return seq,reg,dict(**ir,readout_start_ns=read_start,readout_end_ns=read_end,
            readout_support_contract=contract,native_requests=requests,
            native_sequence_constructed=True,hardware_submitted=False)

    def require_enabled_targets(self,qubits):
        allowed=self.interface.get('enabled_qubits',[])
        if not isinstance(allowed,list) or not qubits or not set(qubits)<=set(allowed):
            raise ValueError('target qubit is not enabled in the current interface config')

    def authorize(self,plan):
        """Execution policy is local configuration, separate from pulse values in a request."""
        self.require_enabled_targets(plan['qubits'])
        if not self.interface.get('acquisition_enabled',False):raise ValueError('native acquisition is disabled in interface config')
        if plan['experiment'] not in self.interface.get('enabled_experiments',[]):raise ValueError('experiment is not enabled')
        if plan.get('compile_only'):raise ValueError('diagnostic plan is compile-only')
        from .plans import PREREQUISITE_EXPERIMENTS as prerequisite_experiments
        from .cz_prerequisite_plans import authorize
        if plan['experiment'] in prerequisite_experiments:
            authorize(plan,self.interface)
            if plan['experiment']=='pair.coupler_timing':
                from .cz_prerequisite_evidence import exchange_source
                if not plan.get('exchange_source'):raise ValueError('hash-bound exchange source required')
                exchange_source(self.root,plan,plan['exchange_source'])
        if plan.get('cz'):
            from .cz_waveforms import NATIVE_CZ_REVISION
            if plan.get('compiler_revision')!=NATIVE_CZ_REVISION:
                raise ValueError('CZ compiler revision changed; reprepare and review pulse support before execution')
            if not self.interface.get('allow_cz_acquisition',False):
                raise ValueError('CZ acquisition awaits independent physical pulse limits and configured profile')
            profile=self.interface.get('cz_profiles',{}).get(plan.get('profile_name'))
            if not profile or not profile.get('enabled'):raise ValueError('CZ profile is not enabled')
            if plan['experiment']=='circuit.run' and not profile.get('gate_verified'):
                raise ValueError('Digital circuits require an independently verified CZ profile')
            if plan['experiment']=='circuit.run':
                from .cz_acceptance import validate_profile
                validate_profile(self.root,profile)
            from .gates import CZPulse
            if CZPulse.from_dict(profile['pulse']).to_dict()!=CZPulse.from_dict(plan['cz']).to_dict():
                raise ValueError('prepared CZ profile differs from configured profile')

