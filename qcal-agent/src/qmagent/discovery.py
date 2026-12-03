"""Bounded, read-only startup discovery. Never performs a measurement."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def model_status(home, *, settings=None, probe=False):
    from .settings import load_settings
    from .credentials import resolve_api_key
    try:
        settings=settings or load_settings(Path(home))
        if settings.policy!='api' or not settings.model:
            return dict(status='unconfigured',label='无模型',model=None)
        result=dict(status='configured',label=settings.model,model=settings.model)
        if settings.api_key_env and not resolve_api_key(settings,Path(home)):
            return dict(result,status='missing_key',label='无模型（未配置密钥）')
        if not probe:return result
        from .api_policy import ApiPolicy
        policy=ApiPolicy(replace(settings,request_timeout=8),config_home=Path(home))
        try:
            message=policy._complete(policy._payload([{'role':'user','content':'Reply OK.'}],24))
            if not message.get('content') and not message.get('reasoning_content'):
                raise ValueError('empty response')
            return dict(result,status='available',verified_model=(policy.last_generation or {}).get('returned_model'))
        finally:policy.close()
    except Exception as exc:
        # Do not expose exception text: HTTP responses may contain credentials.
        return dict(status='unreachable',label='无可用模型',model=getattr(settings,'model',None),error_type=type(exc).__name__)


def simulator_hardware(root, *, reason=None):
    path = Path(root) / 'configs/simulator.json'
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    return dict(
        backend='physical_simulator', synthetic=True, chip=config['chip'],
        qubits=list(config['positions']), positions=config['positions'], pairs=config['pairs'],
        topology_source='configs/simulator.json', reason=reason,
    )


def active_sample(interface, registry):
    source = interface.get('active_sample_registry')
    if source is None:
        return interface['sample_path'], 'configured sample_path'
    registry.cd(source['path'])
    path = registry.get(source['key'])
    if (not isinstance(path, (list, tuple)) or len(path) < 2 or path[0] != ''
            or any(not isinstance(part, str) or not part.strip() for part in path[1:])):
        raise ValueError('Registry active sample must be an absolute Registry path')
    return list(path), 'Registry active sample'


def native_probe(root):
    from qcal_control.backend_lqcs import LQCSBackend
    from lqcs.utils.data_interface import get_registry
    root = Path(root)
    interface = json.loads((root/'configs/lq-interface.json').read_text(encoding='utf-8-sig'))
    backend = LQCSBackend(root, interface)
    connection = backend.connect()
    sample_path, source = active_sample(interface, get_registry())
    same_sample = sample_path == interface.get('sample_path')
    backend.interface['sample_path'] = sample_path
    topology = backend.discover(connected=True)
    qubits = sorted(name for name, device in topology['devices'].items() if device['type'] == 'transmon')
    if not qubits:
        raise ValueError('No transmons found in the connected Registry sample')
    discovered = set(qubits)
    pairs = [pair['qubits'] for pair in topology['pairs']
             if pair['configured_pair'] and set(pair['qubits']) <= discovered]
    enabled = (sorted(discovered.intersection(interface.get('enabled_qubits', [])))
               if same_sample and interface.get('acquisition_enabled') else [])
    return dict(
        backend='local_lqcs', synthetic=False,
        chip=interface['device_id'] if same_sample else sample_path[-1],
        qubits=qubits, sample_path=sample_path, pairs=pairs, acquisition_qubits=enabled,
        identity_source=source, topology_source='live Registry device types and qc_swap',
        actors=connection['actors'], actor_states=connection.get('actor_states', {}),
        actor_namespace=connection.get('namespace'),
    )


def require_native_targets(root, hardware, qubits):
    """Keep automatically discovered samples outside the old chip's acquisition scope."""
    if not set(qubits) <= set(hardware.get('acquisition_qubits', [])):
        raise ValueError('目标比特已发现。请先为当前样品配置采集授权和参数范围。')
    interface = json.loads((Path(root)/'configs/lq-interface.json').read_text(encoding='utf-8-sig'))
    if (interface.get('sample_path') != hardware['sample_path'] or not interface.get('acquisition_enabled')
            or not set(qubits) <= set(interface.get('enabled_qubits', []))):
        raise ValueError('当前采集配置已变更，请重启 Agent')
    if interface.get('active_sample_registry') is not None:
        from qcal_control.backend_lqcs import LQCSBackend
        from lqcs.utils.data_interface import get_registry
        LQCSBackend(root, interface).connect()
        current, _ = active_sample(interface, get_registry())
        if current != hardware['sample_path']:
            raise ValueError('检测到样品已切换，请重启 Agent')
    return interface


def detect_hardware(root, *, timeout=18, runner=subprocess.run):
    root=Path(root).resolve()
    try:
        with tempfile.TemporaryDirectory(prefix='qcal-detect-') as folder:
            output=Path(folder)/'result.json'
            args=[sys.executable,'-X','utf8','-m','qmagent.discovery','--native-probe',str(root),str(output)]
            result=runner(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=timeout,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode!=0:raise RuntimeError('native probe failed')
            return json.loads(output.read_text(encoding='utf-8'))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        return simulator_hardware(root, reason='无法读取当前测控样品，已切换到模拟器')


def discover(root,home):
    with ThreadPoolExecutor(max_workers=2) as pool:
        hardware=pool.submit(detect_hardware,root)
        model=pool.submit(model_status,home,probe=True)
        return dict(hardware=hardware.result(),model=model.result())


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1]!='--native-probe':raise SystemExit(2)
    result=native_probe(sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
