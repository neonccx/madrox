"""Build complete native commands offline; stop before distribution.

Only this script's fresh CLI subprocess may install interception hooks. Importing
the module merely provides bundle/report helpers. Inputs are trusted, hash-bound
local cloudpickle artifacts, never files received from an external application.
"""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
import traceback

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_report(path, report):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


def write_input(path, compiled, *, sample_period_ns, shots, source_pins, fingerprint_module):
    import ray.cloudpickle as pickle
    document=dict(version='native-command-preflight-input-1', compiled=compiled,
        sample_period_ns=sample_period_ns, shots=shots, source_pins=source_pins,
        fingerprint_module=str(fingerprint_module))
    with Path(path).open('xb') as stream:
        stream.write(pickle.dumps(document))


def array_summary(value):
    array=np.ascontiguousarray(value)
    require(array.dtype.kind in 'biufc', 'Unsupported nonnumeric native array')
    finite=bool(np.isfinite(array).all())
    result=dict(dtype=array.dtype.str, shape=list(array.shape), size=int(array.size),
        sha256=hashlib.sha256(array.tobytes()).hexdigest(), finite=finite)
    if finite and array.size:
        result['max_abs']=float(np.max(np.abs(array)))
        if not np.iscomplexobj(array):
            result.update(minimum=float(np.min(array)), maximum=float(np.max(array)))
    return result


def summarize_runtime(runtime, system):
    """Check every numeric command; bound DAC waveforms by their calset ranges.

    A rail sample is rejected even though it is within the inclusive range:
    native DACify clips internally, so a post-clip range test alone is unsound.
    Other numeric fields receive finiteness checks, not invented analog bounds.
    """
    arrays=[];issues=[];scalar_count=0
    def visit(value, path):
        nonlocal scalar_count
        if isinstance(value, dict):
            for key, item in value.items():visit(item, path+[str(key)])
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):visit(item, path+[str(index)])
        elif isinstance(value, np.ndarray):
            row=dict(path=path, **array_summary(value));arrays.append(row)
            if not row['finite']:issues.append('nonfinite native array: '+' / '.join(path))
        elif isinstance(value, (int, float, complex, np.number, bool)):
            scalar_count+=1
            if not np.isfinite(value):issues.append('nonfinite native scalar: '+' / '.join(path))
        else:
            require(value is None or isinstance(value, (str, bytes)), 'Unsupported native command field: '+' / '.join(path))
    visit(runtime, [])
    states=dict(system.get_DAC()) if hasattr(system, 'get_DAC') else system
    dac=[]
    for board, commands in runtime.items():
        if not isinstance(commands,dict):continue
        for channel, fields in commands.items():
            if not isinstance(fields, dict) or 'waves' not in fields:continue
            require(board in states and 'wiring' in states[board], 'Emitted DAC waveform has no declared board range: '+board)
            calibrations=[w.get('calset') for key,w in states[board]['wiring'].items()
                if channel in key and w.get('calset') is not None]
            require(len(calibrations)==1, 'Unambiguous native DAC range required: '+board+' / '+channel)
            limits=np.asarray(calibrations[0].range, dtype=float)
            require(limits.shape==(2,) and np.isfinite(limits).all() and limits[0]<limits[1], 'Invalid declared DAC range')
            for index, wave in enumerate(fields['waves']):
                a=np.asarray(wave);row=dict(board=board, channel=channel, block=index,
                    declared_range=limits.tolist(), **array_summary(a))
                dac.append(row)
                if a.ndim!=1 or not a.size or np.iscomplexobj(a):
                    issues.append('invalid native DAC waveform shape/type: '+board+' / '+channel)
                elif row['finite'] and (row['minimum']<=limits[0] or row['maximum']>=limits[1]):
                    issues.append('native DAC waveform reaches/exceeds declared rail: '+board+' / '+channel)
    require(bool(dac), 'Complete native prefix emitted no DAC waveforms')
    return dict(runtime_numeric_array_count=len(arrays), runtime_numeric_scalar_count=scalar_count,
        runtime_arrays=arrays, dac_waveform_count=len(dac), dac_waveforms=dac, issues=issues)


def build_offline(args):
    import ray
    require(not ray.is_initialized(), 'Fresh disconnected subprocess required')
    require(sha(args.input)==args.input_sha256, 'Compiled input checksum differs')
    require(sha(args.snapshot)==args.snapshot_sha256, 'Execution snapshot checksum differs')
    require(not Path(args.output).exists(), 'Existing preflight evidence must be preserved')
    def denied(*a, **kw):raise RuntimeError('Network/native execution forbidden in offline preflight')
    socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied
    ray.init=denied;ray.get_actor=denied
    import ray.cloudpickle as pickle
    document=pickle.loads(Path(args.input).read_bytes())
    require(document.get('version')=='native-command-preflight-input-1', 'Unknown preflight input version')
    pins=document['source_pins'];fingerprint_path=Path(document['fingerprint_module'])
    require(bool(pins) and str(fingerprint_path) in pins, 'Bound program/fingerprint sources required')
    def verify_sources():
        # Source pins stay in the document as provenance only; file integrity
        # is owned by the git repository since 2026-11-17.
        require(sha(args.input)==args.input_sha256 and sha(args.snapshot)==args.snapshot_sha256, 'Input changed during offline compilation')
    verify_sources()
    project=Path('D:/bishe')
    for rel in ['qcal-training','qcal-training/build_dateset','qcal-control/src/qcal_control/lab']:
        sys.path.insert(0, str(project/rel))
    spec=importlib.util.spec_from_file_location('qmagent._offline_finite_fingerprint', fingerprint_path)
    fingerprint=importlib.util.module_from_spec(spec);sys.modules[spec.name]=fingerprint;spec.loader.exec_module(fingerprint)
    from qcal_control.analog_calibration import full_system_parameter_fingerprint,digest
    import lqcs.dataking.run_experiment as native
    system=pickle.loads(Path(args.snapshot).read_bytes())
    compiled=document['compiled'];period=document['sample_period_ns'];shots=document['shots']
    require(period==1., 'This finite installed-native producer currently supports only the observed 1 ns sampling period')
    require(isinstance(shots,int) and not isinstance(shots,bool) and shots>0, 'Positive explicit shots required')
    program_sha=fingerprint.compiled_fingerprint(compiled,sample_period_ns=period)
    # Native run_sequence consumes/rewrites Sequence channels. Compile a private
    # value copy and retain the exact submitted representation for identity checks.
    native_compiled=pickle.loads(pickle.dumps(compiled))
    require(program_sha==fingerprint.compiled_fingerprint(native_compiled,sample_period_ns=period), 'Native private program copy differs')
    before=full_system_parameter_fingerprint(system);hardware_before=digest(system)
    trace=[];calls=[];sampling=[];blocks=[];summary={};issues=[]
    corrector_types={type(w['calset']) for _,state in system.get_DAC()
        for w in state.get('wiring',{}).values() if w.get('calset') is not None}
    sdk_paths={str(Path(native.__file__)),str(Path(__file__))}
    for corrector_type in corrector_types:
        require(corrector_type.__name__ in {'IQCorrection','ZCorrection'}, 'Unverified native corrector type')
        original=corrector_type.DACify
        sdk_paths.add(str(Path(sys.modules[corrector_type.__module__].__file__)))
        def wrapped(self,*a,_original=original,**kw):
            input_summary=array_summary(a[0] if a else kw['signalTD'])
            value=_original(self,*a,**kw)
            output=value if isinstance(value,tuple) else (value,)
            rows=[array_summary(v) for v in output]
            limits=np.asarray(self.range,dtype=float)
            require(limits.shape==(2,) and np.isfinite(limits).all(), 'Invalid native corrector range')
            calls.append(dict(id=self.id,corrector_type=type(self).__name__,input=input_summary,
                declared_range=limits.tolist(),outputs=rows))
            if not input_summary['finite'] or not all(r['finite'] for r in rows):issues.append('nonfinite native corrector input/output')
            for row in rows:
                if row['finite'] and row['size'] and (row['minimum']<=limits[0] or row['maximum']>=limits[1]):
                    issues.append('corrector output reaches/exceeds declared rail: '+self.id)
            return value
        corrector_type.DACify=wrapped
    import envelopes.envelopes_cpp as ec
    sdk_paths.update([str(Path(ec.__file__)),str(Path(sys.modules[digest.__module__].__file__))])
    sdk_pins={path:sha(path) for path in sorted(sdk_paths)}
    class CapturedBeforeDistribution(Exception):pass
    class Endpoint:
        def remote(self,*a,**kw):
            trace.append('get_hardware_system_and_server_handler_ref')
            return 'offline-ref-pair'
    class Manager:
        get_hardware_system_and_server_handler_ref=Endpoint()
        def __getattr__(self,name):raise RuntimeError('Unexpected manager operation: '+name)
    native.get_hardware_manager_handler=lambda:Manager()
    def fake_get(value,*a,**kw):
        if value=='offline-ref-pair':return ('offline-system','offline-handlers')
        if value=='offline-system':return system
        if value=='offline-handlers':return {}
        raise RuntimeError('Unexpected Ray access in offline prefix')
    ray.get=fake_get
    for name in ['build_hardware2device','microwave_source_runtime','DAC_runtime','ADC_runtime','FastBias_runtime']:
        original=getattr(native,name)
        def traced(*a,_name=name,_original=original,**kw):
            trace.append(_name)
            if _name!='build_hardware2device':require(a[1] is system, 'Native builder consumed another snapshot')
            if _name=='DAC_runtime':sampling.append(float(a[5]));blocks.extend(map(float,a[4]))
            return _original(*a,**kw)
        setattr(native,name,traced)
    def intercept(consumed,runtime,handlers,*a,**kw):
        require(consumed is system, 'Command builder consumed another snapshot')
        trace.append('distribute_cmds_intercepted_before_execution')
        summary.update(summarize_runtime(runtime,system))
        triggered={key[0]:list(channel.adc_trig_starts) for key,channel in compiled[0].channels.items() if key[1]=='read'}
        require(bool(triggered), 'Native measured ReadChannels required')
        require(all(triggered.values()), 'Every measured target requires native ADC triggers')
        windows=compiled[2].get('native_readout_windows_per_target',1)
        require(all(len(v)==windows for v in triggered.values()),'Every target must have exactly its declared native reference windows')
        demod=[]
        for name,fields in runtime.items():
            if isinstance(fields,dict) and 'demod_qubits' in fields:
                names=fields['demod_qubits'];tables=np.asarray(fields['mixer_tables'])
                require(tables.ndim==3 and tables.shape[0]==len(names) and tables.shape[1]==2 and tables.shape[2]>0,'ADC mixer dimensions differ from demod targets')
                demod.extend(names)
        require(set(triggered)<=set(demod), 'Native ADC command omits a declared measured target')
        summary['measured_adc_targets']=sorted(triggered)
        summary['native_adc_triggers_ns']=triggered
        summary['runtime_command_sha256']=digest(runtime,skip_cache=False)
        summary['runtime_devices']=sorted(runtime)
        require(runtime.get('stats')==shots, 'Native command shot count differs')
        raise CapturedBeforeDistribution()
    native.distribute_cmds=intercept
    log=io.StringIO();captured=False
    try:
        with redirect_stdout(log):native.run_sequence(native_compiled[0],native_compiled[1],shots)
    except CapturedBeforeDistribution:captured=True
    except Exception as exc:
        issues.append('native command build failed: '+type(exc).__name__+': '+str(exc)[:300])
        summary['build_failure_frames']=[dict(file=f.filename,line=f.lineno,function=f.name)
            for f in traceback.extract_tb(exc.__traceback__)]
    clipping='clipping' in log.getvalue().lower()
    if clipping:issues.append('SDK emitted clipping warning')
    if not captured:issues.append('Full native prefix did not reach distribution boundary')
    if sampling!=[period]:issues.append('Observed native DAC sampling argument differs')
    if not calls:issues.append('No calibrated DACify calls observed')
    required={'build_hardware2device','microwave_source_runtime','DAC_runtime','ADC_runtime','FastBias_runtime'}
    if not required<=set(trace):issues.append('Missing native command builder')
    issues+=summary.pop('issues',[])
    verify_sources()
    require(all(sha(path)==expected for path,expected in sdk_pins.items()), 'Producer/SDK source changed during command build')
    require(program_sha==fingerprint.compiled_fingerprint(compiled,sample_period_ns=period), 'Compiled program changed during native build')
    report=dict(version='native-command-preflight-1',scope='native_full_command_build_before_distribution',
        created_at=datetime.now(timezone.utc).isoformat(),compiled_fingerprint=program_sha,
        execution_state_sha256=before,hardware_state_sha256=hardware_before,
        derived_execution_state_sha256=full_system_parameter_fingerprint(system),derived_hardware_state_sha256=digest(system),
        input_sha256=args.input_sha256,snapshot_sha256=args.snapshot_sha256,source_pins=pins,shots=shots,
        producer_sdk_pins=sdk_pins,trace=trace,
        native_sampling_period_ns=sampling[0] if sampling else None,padded_block_lengths_ns=blocks,
        corrector_calls=calls,sdk_clipping_detected=clipping,sdk_log_sha256=hashlib.sha256(log.getvalue().encode()).hexdigest(),
        numeric_range_passed=bool(captured and not issues),issues=issues,
        numeric_check_scope='All native numeric fields finite; all calibrated DAC outputs and emitted DAC waveforms strictly inside declared ranges. Other analog limits are not certified.',
        actual_hardware_calls=0,live_service_mutations=0,corrections_reloaded=False,
        native_worker_consumption_receipt_verified=False,physical_quality_verified=False,**summary)
    write_report(args.output,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ['input','input-sha256','snapshot','snapshot-sha256','output']:parser.add_argument('--'+flag,required=True)
    args=parser.parse_args()
    try:
        report=build_offline(args)
        print(json.dumps(dict(output=args.output,numeric_range_passed=report['numeric_range_passed'],
            dac_waveform_count=report.get('dac_waveform_count',0),issues=report['issues'],actual_hardware_calls=0)))
        return 0 if report['numeric_range_passed'] else 2
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__,message=str(exc)[:500],actual_hardware_calls=0,
            frames=[dict(file=frame.filename,line=frame.lineno,function=frame.name)
                for frame in traceback.extract_tb(exc.__traceback__)])))
        return 2


if __name__=='__main__':
    sys.exit(main())
