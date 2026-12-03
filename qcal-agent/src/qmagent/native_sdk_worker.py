"""Reuse SDK imports; every request still runs the original full command prefix."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def raw_sha(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def send(value):
    sys.stdout.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
    sys.stdout.flush()


def serve(config):
    import socket
    import ray
    import ray.cloudpickle as pickle
    def denied(*a, **kw):
        raise RuntimeError('Network/native execution forbidden in offline preflight')
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = denied
    ray.init = ray.get_actor = denied
    if ray.is_initialized():
        raise RuntimeError('Disconnected SDK worker required')
    roots = [Path(p).resolve() for p in config['input_roots']]
    output_root = Path(config['output_root']).resolve()
    snapshot = Path(config['snapshot']).resolve()
    # Runtime package selection mirrors the frozen source activation, without
    # invoking Ray or reading live services in this disconnected child.
    with redirect_stdout(sys.stderr):
        for directory in ['D:/bishe/qcal-training','D:/bishe/qcal-training/build_dateset','D:/bishe/qcal-control/src/qcal_control/lab']:
            sys.path.insert(0,directory)
        producer = load('_fast_offline_producer', config['producer'])
        import lqcs.dataking.run_experiment as native
        system = pickle.loads(snapshot.read_bytes())
    correctors = {type(w['calset']) for _, state in system.get_DAC()
        for w in state.get('wiring', {}).values() if w.get('calset') is not None}
    native_names = ['get_hardware_manager_handler', 'distribute_cmds', 'build_hardware2device',
                    'microwave_source_runtime', 'DAC_runtime', 'ADC_runtime', 'FastBias_runtime']
    producer.sha = raw_sha
    send(dict(ok=True, event='ready', pid=os.getpid(), parent_pid=os.getppid()))
    for line in sys.stdin:
        request = json.loads(line)
        source, output = Path(request['input']).resolve(), Path(request['output']).resolve()
        if not any(source.is_relative_to(p) for p in roots) or not output.is_relative_to(output_root):
            raise ValueError('Offline request escapes explicit input/output scope')
        if Path(request['snapshot']).resolve() != snapshot:
            raise ValueError('Offline request changed its frozen execution snapshot')
        hooks = [(native, name, getattr(native, name)) for name in native_names]
        hooks += [(cls, 'DACify', cls.DACify) for cls in correctors]
        hooks += [(ray, 'get', ray.get)]
        old_path = list(sys.path)
        started = time.monotonic()
        try:
            # build_offline loads a new private system and program every
            # time. Only imported code persists.
            with redirect_stdout(sys.stderr):
                report = producer.build_offline(SimpleNamespace(**request))
            send(dict(ok=True, pid=os.getpid(), output=request['output'],
                input_sha256=request['input_sha256'], numeric_range_passed=report['numeric_range_passed'],
                wall_seconds=time.monotonic()-started, actual_hardware_calls=0))
        finally:
            for obj, name, original in reversed(hooks):
                setattr(obj, name, original)
            sys.path[:] = old_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha', required=True)
    args = parser.parse_args()
    if raw_sha(args.config) != args.config_sha:
        raise ValueError('Offline worker configuration checksum differs')
    serve(json.loads(Path(args.config).read_text(encoding='utf-8')))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        send(dict(ok=False, error=type(exc).__name__+': '+str(exc)[:1000], pid=os.getpid(), actual_hardware_calls=0))
        raise
