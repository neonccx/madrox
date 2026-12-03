"""Natural state preparation and native/ideal circuit execution."""
import json
import math
from pathlib import Path
import re
import numpy as np
from qcal_control.circuits import state_circuit, validate_circuit, build_native_plan, ideal_result, DOUBLE, SINGLE
from qcal_control.storage import write_json, read_json, RunStore


def parse_circuit(text,qubits):
    lower=text.lower()
    if not qubits:return None
    if '制备' in text or 'prepare' in lower:
        match=re.search(r'[|｜]([01+\-i]+)[>⟩]',lower)
        name=match[1] if match else next((s for s in ('bell','ghz') if s in lower),None)
        if name is not None:return state_circuit(qubits,name)
    gates=[]
    for m in re.finditer(r'(?<![a-z0-9_])(cnot|swap|rx|ry|rz|vz|cz|cx|sdg|tdg|x|y|z|h|s|t)(?![a-z0-9_])|虚\s*z',lower):
        name=(m[1] or 'VZ').upper();tail=lower[m.end():]
        if not re.search(r'门|执行|应用|旋转|rotate|apply|circuit|线路',lower):continue
        targets=qubits if name in DOUBLE else [qubits[0]]
        if name not in DOUBLE and len(qubits)!=1:raise ValueError('多比特线路请明确每个单比特门的目标，或使用/circuit JSON')
        gate=dict(gate=name,qubits=targets)
        if name in {'RX','RY','RZ','VZ'}:
            angle=re.match(r'\s*(?:门|旋转|角度|为|=|\(|：|:)*\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(度|deg|rad|弧度)?',tail)
            if not angle:raise ValueError('旋转门请给角度，例如 RZ 90度 或 RZ 1.5708 rad')
            if angle[2] is None:raise ValueError('旋转角度请注明度或rad')
            gate['angle_rad']=float(angle[1])*(math.pi/180 if angle[2] in {'度','deg'} else 1)
        gates.append(gate)
    return validate_circuit(dict(qubits=qubits,gates=gates)) if gates else None


def execute_circuit(workspace,request):
    request=validate_circuit(request)
    if not set(request['qubits'])<=set(workspace.discovery['hardware']['qubits']):raise ValueError('Circuit targets not discovered on current chip')
    from datetime import datetime
    stamp=datetime.now().strftime('%Y%m%dT%H%M%S%f')
    ideal=ideal_result(request)
    if workspace.discovery['hardware']['synthetic']:
        folder=workspace.folder/'circuits'/('simulated-'+stamp);folder.mkdir(parents=True)
        write_json(folder/'request.json',request);write_json(folder/'ideal_result.json',ideal)
        # Ideal shot sampling is labeled separately from the physical calibration simulator.
        rng=np.random.default_rng();bits=list(ideal['probabilities']);p=list(ideal['probabilities'].values())
        samples=rng.choice(len(bits),size=request['shots'],p=np.asarray(p)/sum(p))
        counts={b:int(np.sum(samples==i)) for i,b in enumerate(bits)}
        result=dict(synthetic=True,backend='ideal_statevector_sampler',shots=request['shots'],counts=counts,
                    phase_verified=False,target_state_verified=False,ideal=ideal)
        np.savez_compressed(folder/'raw_samples.npz',basis_state_indices=samples)
        write_json(folder/'result.json',result)
        plot_counts(counts,folder/'plot.png','IDEAL SIMULATION · computational-basis samples')
        workspace.record('result','量子线路理想模拟完成（非真机）',attempt=str(folder),analysis=result,synthetic=True)
        return result
    from qcal_control.backend_lqcs import LQCSBackend
    from qcal_control.runner import execute
    from .discovery import require_native_targets
    interface = require_native_targets(workspace.root, workspace.discovery['hardware'], request['qubits'])
    profiles=read_json(workspace.root/'configs/cz-profiles.json')['profiles'];profile=None
    if request.get('profile'):
        profile=profiles.get(request['profile'])
        if not profile:raise ValueError('Unknown CZ profile')
    if any(g['gate'] in DOUBLE for g in request['gates']) and profile is None:
        raise ValueError('双比特门需要有效CZ profile；当前未指定，未下发仪器')
    backend=LQCSBackend(workspace.root,dict(interface,cz_profiles=profiles))
    coupler=profile['pulse']['coupler'] if profile else None
    devices,wiring=backend.snapshot(request['qubits'],coupler)
    # Use this workspace's accepted per-qubit values, never another batch's target.
    for qubit in request['qubits']:
        if qubit in workspace.native:
            snap=workspace.native[qubit].seed_snapshot(workspace.native[qubit].current())
            local=next(q for q in snap['registry_snapshot'] if q['__name__']==qubit)
            for key in ('fread','fc_read','f10','fc','f21','PiGate','PiHalf','ReadIn'):
                if key in local:devices[qubit][key]=local[key]
    from qcal_control.backend_lqcs import align_joint
    devices=align_joint(devices,request['qubits'],wiring,coupler)
    plan=build_native_plan(request,devices,profile)
    if profile:plan['profile_name']=request['profile']
    if workspace.stop_requested.is_set():
        workspace.record('status','量子线路已停止，未提交硬件采集')
        return dict(status='stopped',synthetic=False,hardware_submitted=False)
    backend.authorize(plan)  # Fail before creating/submitting a hardware run.
    store=RunStore.create(workspace.folder/'circuits',plan,devices,wiring)
    write_json(store.path/'request.json',request);write_json(store.path/'ideal_result.json',ideal)
    write_json(store.path/'interface.json',interface)
    if workspace.stop_requested.is_set():
        (store.path/'STOP_REQUESTED').touch()
        store.update(status='stopped',reason='User stop before execution')
        workspace.record('status','量子线路已停止，未提交硬件采集')
        return store.read()
    workspace.record('execution','量子线路开始真实执行',directory=str(store.path),synthetic=False)
    result=execute(store.path,backend,workspace.root,progress=lambda message:workspace.record('execution',message))
    if result.get('status')!='completed':
        workspace.record('status','量子线路已停止，保留已保存的数据',directory=str(store.path),synthetic=False)
        return result
    analysis=read_json(store.path/'analysis.json')
    from qcal_control.circuits import nominal_tomography
    analysis['state_tomography']=nominal_tomography(request['qubits'],analysis['rows'],ideal)
    write_json(store.path/'analysis.json',analysis)
    workspace.record('result','量子线路真实执行完成；态验证请查看测量基与结果',attempt=str(store.path),analysis=analysis,synthetic=False)
    return result


def plot_counts(counts,path,title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure=Figure(figsize=(9,4),layout='constrained');ax=figure.subplots();ax.bar(list(counts),list(counts.values()),color='#138579')
    ax.set(title=title,xlabel='Bitstring',ylabel='Shots');FigureCanvasAgg(figure).print_png(str(path))
