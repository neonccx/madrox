/* Structured launchers share the chat controller, task queue and saved session. */
(function () {
  'use strict';
  const single = new Set(['I','X','Y','Z','H','S','SDG','T','TDG','RX','RY','RZ','VZ']);
  const double = new Set(['CZ','CX','CNOT','SWAP']);
  function qubitsFrom(value, hardware) {
    const qubits = value.trim().split(/[,，、;；\s]+/).filter(Boolean).map(q => q.replace(/^q?(\d+)[_-](\d+)$/i,'q$1_$2'));
    if (!qubits.length) throw Error('请选择或填写比特');
    if (new Set(qubits).size !== qubits.length) throw Error('比特不能重复');
    if (qubits.some(q => !hardware.qubits.includes(q))) throw Error('当前芯片未发现指定比特');
    return qubits;
  }
  function calibrationText(target, hardware) {
    const qubits = target === '*' ? (hardware.synthetic ? hardware.qubits : (hardware.acquisition_qubits || [])) : qubitsFrom(target, hardware);
    if (!qubits.length) throw Error('请选择比特');
    return '对' + qubits.join('、') + '做全流程校准';
  }
  function templateGates(name, qubits, angle) {
    if (name === 'bell' || name === 'ghz') {
      if (qubits.length < 2 || (name === 'bell' && qubits.length !== 2)) throw Error('Bell 需要两个比特，GHZ 至少需要两个比特');
      return [{gate:'H',qubits:[qubits[0]]},...qubits.slice(1).map(q => ({gate:'CX',qubits:[qubits[0],q]}))];
    }
    if (qubits.length !== 1) throw Error('此模板需要一个比特');
    const target = [qubits[0]];
    if (name === 'h') return [{gate:'H',qubits:target}];
    if (name === 'x') return [{gate:'X',qubits:target}];
    if (name === 'vz') {
      if (!Number.isFinite(Number(angle))) throw Error('请填写有限的相位角');
      return [{gate:'H',qubits:target},{gate:'VZ',qubits:target,angle_rad:Number(angle)*Math.PI/180}];
    }
    return [];
  }
  function circuitRequest(form, hardware) {
    const qubits = qubitsFrom(form.qubits, hardware);
    if (qubits.length > (hardware.synthetic ? 6 : 3)) throw Error('当前环境最多支持' + (hardware.synthetic ? 6 : 3) + '个线路比特');
    const shots = Number(form.shots);
    if (!Number.isInteger(shots) || shots < 256 || shots > 1000) throw Error('shots 必须为 256～1000 的整数');
    let gates;
    try { gates = JSON.parse(form.gates); } catch (_) { throw Error('门序列需要有效的 JSON 数组'); }
    if (!Array.isArray(gates) || gates.length > 256) throw Error('门序列需要数组，最多 256 个门');
    for (const gate of gates) {
      if (!gate || (!single.has(gate.gate) && !double.has(gate.gate))) throw Error('门名称不在支持目录内');
      const count = double.has(gate.gate) ? 2 : 1;
      if (!Array.isArray(gate.qubits) || gate.qubits.length !== count || new Set(gate.qubits).size !== count || gate.qubits.some(q => !qubits.includes(q))) throw Error('门的目标与所选比特不一致');
      if (['RX','RY','RZ','VZ'].includes(gate.gate) && (typeof gate.angle_rad !== 'number' || !Number.isFinite(gate.angle_rad))) throw Error('旋转门需要有限的 angle_rad（弧度）');
    }
    let bases = ['Z'.repeat(qubits.length)];
    if (form.basis === 'xyz') {
      if (qubits.length > 3) throw Error('X/Y/Z 组合测量最多选择三个比特，更多比特请使用 Z 基');
      bases = [''];
      for (const q of qubits) bases = bases.flatMap(prefix => ['X','Y','Z'].map(b => prefix+b));
    }
    const request = {qubits,gates,shots,bases};
    if (form.profile && form.profile.trim()) request.profile = form.profile.trim();
    return request;
  }
  const api = {calibrationText, templateGates, circuitRequest};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof document === 'undefined') return;
  window.QcalActions = api;
  const byId = id => document.getElementById(id);
  function environment() {
    if (!state) throw Error('正在检测环境，请稍后');
    return state.discovery.hardware;
  }
  function contextLabel(circuit) {
    const hardware = environment();
    return (hardware.synthetic ? (circuit ? '理想线路模拟 · Z 基采样' : '物理模拟器') : '真机 · '+hardware.chip) + ' · 数据保存到当前会话';
  }
  function error(id, message) { byId(id).textContent = message; byId(id).hidden = !message; }
  function currentTarget() { return selected || state.current_qubit || ''; }
  function sync() {
    if (!state) return;
    for (const id of ['open-calibration','open-circuit']) byId(id).disabled = state.busy;
    const available = ['available','configured'].includes(state.discovery.model.status);
    byId('start-calibration').disabled = state.busy || !available || !byId('calibration-target').value;
    byId('run-circuit').disabled = state.busy;
  }
  api.sync = sync;
  byId('open-calibration').onclick = () => {
    try {
      const hardware = environment();
      const eligible = hardware.synthetic ? hardware.qubits : (hardware.acquisition_qubits || []);
      if (!eligible.length) throw Error('已发现拓扑。当前样品尚未授权采集。');
      const target = byId('calibration-target'); target.replaceChildren(new Option('请选择比特',''));
      for (const q of eligible) target.add(new Option(q,q));
      target.add(new Option('全部 '+eligible.length+' 个比特（顺序执行）','*'));
      target.value = currentTarget();
      byId('calibration-context').textContent = contextLabel(false);
      byId('calibration-model').textContent = '模型：'+state.discovery.model.label;
      error('calibration-error', ['available','configured'].includes(state.discovery.model.status) ? '' : '未检测到可用模型，请先在 CLI 配置模型或密钥。');
      sync(); byId('calibration-dialog').showModal();
    } catch (e) { toast(e.message); }
  };
  byId('calibration-target').onchange = sync;
  byId('calibration-form').onsubmit = async event => {
    event.preventDefault(); error('calibration-error','');
    try {
      const request = calibrationText(byId('calibration-target').value,environment());
      byId('start-calibration').disabled = true;
      await post('/api/chat',{text:request}); byId('calibration-dialog').close(); await refresh();
    } catch (e) { error('calibration-error',e.message); } finally { sync(); }
  };
  function rebuildTemplate() {
    error('circuit-error','');
    const name = byId('circuit-template').value;
    byId('circuit-phase-row').hidden = name !== 'vz';
    if (name === 'custom') return;
    if (!byId('circuit-qubits').value.trim()) { byId('circuit-gates').value = ''; return; }
    try {
      const qubits = qubitsFrom(byId('circuit-qubits').value,environment());
      byId('circuit-gates').value = JSON.stringify(templateGates(name,qubits,Number(byId('circuit-angle').value)),null,2);
    } catch (e) { byId('circuit-gates').value = ''; error('circuit-error',e.message); }
  }
  byId('open-circuit').onclick = () => {
    try {
      const hardware = environment(); byId('circuit-context').textContent = contextLabel(true);
      byId('circuit-basis').value = hardware.synthetic ? 'z' : 'xyz';
      byId('circuit-basis').querySelector('option[value="xyz"]').disabled = hardware.synthetic;
      const target = currentTarget();
      if (target) byId('circuit-qubits').value = target;
      rebuildTemplate(); sync(); byId('circuit-dialog').showModal();
    } catch (e) { toast(e.message); }
  };
  byId('circuit-template').onchange = rebuildTemplate;
  byId('circuit-qubits').oninput = rebuildTemplate;
  byId('circuit-angle').oninput = rebuildTemplate;
  byId('circuit-gates').oninput = () => { byId('circuit-template').value = 'custom'; byId('circuit-phase-row').hidden = true; error('circuit-error',''); };
  byId('circuit-form').onsubmit = async event => {
    event.preventDefault(); error('circuit-error','');
    try {
      const request = circuitRequest({qubits:byId('circuit-qubits').value,gates:byId('circuit-gates').value,shots:byId('circuit-shots').value,basis:byId('circuit-basis').value,profile:byId('circuit-profile').value},environment());
      byId('run-circuit').disabled = true;
      await post('/api/chat',{text:'/circuit '+JSON.stringify(request)});
      byId('circuit-dialog').close(); await refresh();
    } catch (e) { error('circuit-error',e.message); } finally { sync(); }
  };
  for (const button of document.querySelectorAll('[data-close-dialog]')) button.onclick = () => byId(button.dataset.closeDialog).close();
  sync();
})();
