let state = null;
let selected = null;
let token = '';
let rendered = new Set();
let sessionDirectory = '';
let topologySignature = '';
let sending = false;
let savingEffort = false;
let savingDataset = false;
let refreshPending;
let followMessages = true;

const $ = selector => document.querySelector(selector);
const input = $('#input');
const resultsViewport = matchMedia('(max-width: 1080px)');
const chipViewport = matchMedia('(max-width: 760px)');
const panes = {
  chip: {panel: $('#chip-panel'), toggle: $('#chip-toggle'), viewport: chipViewport},
  results: {panel: $('#results-panel'), toggle: $('#results-toggle'), viewport: resultsViewport},
};

function text(tag, content, className) {
  const node = document.createElement(tag);
  node.textContent = content;
  if (className) node.className = className;
  return node;
}

let toastTimer;
function toast(message) {
  const notice = $('#toast');
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { notice.hidden = true; }, 5500);
}

async function post(path, body) {
  const response = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Qcal-Token': token},
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || response.statusText);
  return result;
}

function setPane(name, {restoreFocus = true} = {}) {
  const layout = $('.layout');
  const previous = layout.dataset.pane;
  const open = name && panes[name].viewport.matches ? name : '';
  layout.dataset.pane = open;
  $('.panel-scrim').hidden = !open;
  $('.conversation').inert = !!open;
  for (const [key, {panel, toggle}] of Object.entries(panes)) {
    toggle.setAttribute('aria-expanded', String(key === open));
    panel.inert = !!open && key !== open;
  }
  if (open) panes[open].panel.querySelector('[data-close-pane]').focus();
  else if (previous && restoreFocus && panes[previous].viewport.matches) panes[previous].toggle.focus();
}

for (const [name, {toggle, viewport}] of Object.entries(panes)) {
  toggle.onclick = () => setPane($('.layout').dataset.pane === name ? '' : name);
  viewport.addEventListener('change', event => {
    if (!event.matches && $('.layout').dataset.pane === name) setPane('', {restoreFocus: false});
  });
}
for (const button of document.querySelectorAll('[data-close-pane], .panel-scrim')) {
  button.onclick = () => setPane('');
}
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && $('.layout').dataset.pane) setPane('');
});

function select(qubit, {focus = false, closePane = true} = {}) {
  selected = qubit;
  $('#selected').textContent = qubit || '未选择';
  for (const node of $('#chip').querySelectorAll('.qnode')) {
    const active = node.dataset.qubit === selected;
    node.classList.toggle('selected', active);
    node.setAttribute('aria-pressed', String(active));
    if (active && focus && !chipViewport.matches) node.focus();
  }
  if (closePane && $('.layout').dataset.pane === 'chip') setPane('');
}

function chipPoints(hardware) {
  const ids = hardware.qubits;
  if (!ids.length) return {};
  let coordinates;
  if (hardware.positions && ids.every(id => Array.isArray(hardware.positions[id]))) {
    coordinates = ids.map(id => hardware.positions[id]);
  } else if (ids.every(id => /^q\d+_\d+$/.test(id))) {
    coordinates = ids.map(id => {
      const [row, column] = id.slice(1).split('_').map(Number);
      return [column, -row];
    });
  } else {
    const columns = Math.ceil(Math.sqrt(ids.length));
    coordinates = ids.map((id, i) => [i % columns, Math.floor(i / columns)]);
  }
  const xs = coordinates.map(([x]) => x);
  const ys = coordinates.map(([, y]) => y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const scale = 240 / Math.max(maxX - minX, maxY - minY, 1);
  return Object.fromEntries(ids.map((id, i) => [id, [
    150 + (xs[i] - (minX + maxX) / 2) * scale,
    150 + (ys[i] - (minY + maxY) / 2) * scale
  ]]));
}
function drawChip() {
  if (!state) return;
  const svg = $('#chip');
  const hardware = state.discovery.hardware;
  const signature = JSON.stringify([hardware.chip, hardware.qubits, hardware.positions, hardware.pairs]);
  if (signature === topologySignature) return;
  topologySignature = signature;
  svg.replaceChildren();
  const points = chipPoints(hardware);
  const ns = 'http://www.w3.org/2000/svg';
  for (const [from, to] of hardware.pairs) {
    if (!Object.hasOwn(points, from) || !Object.hasOwn(points, to)) continue;
    const line = document.createElementNS(ns, 'line');
    const [x1, y1] = points[from], [x2, y2] = points[to];
    for (const [key, value] of Object.entries({x1, y1, x2, y2, class: 'chip-edge'})) {
      line.setAttribute(key, value);
    }
    svg.append(line);
  }
  for (const [qubit, [x, y]] of Object.entries(points)) {
    const group = document.createElementNS(ns, 'g');
    group.setAttribute('class', 'qnode');
    group.setAttribute('role', 'button');
    group.setAttribute('tabindex', '0');
    group.setAttribute('aria-label', '选择比特 ' + qubit);
    group.dataset.qubit = qubit;
    const circle = document.createElementNS(ns, 'circle');
    for (const [key, value] of Object.entries({cx:x, cy:y, r:20})) {
      circle.setAttribute(key, value);
    }
    const label = document.createElementNS(ns, 'text');
    for (const [key, value] of Object.entries({x, y, 'text-anchor':'middle', 'dominant-baseline':'central'})) {
      label.setAttribute(key, value);
    }
    label.textContent = qubit;
    group.append(circle, label);
    group.addEventListener('click', () => select(qubit));
    group.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        select(qubit, {focus: true});
      }
    });
    svg.append(group);
  }
}

const eventLabels = {user:'你', assistant:'Madrox', decision:'决策', result:'实验结果', error:'运行错误'};
function eventNode(event) {
  const node = text('article', '', 'msg ' + event.kind);
  node.id = 'message-' + event.index;
  const label = eventLabels[event.kind];
  if (label) node.append(text('div', label, 'who'));
  if (event.kind === 'plan' || event.kind === 'reasoning') {
    const detail = document.createElement('details');
    detail.append(text('summary', event.kind === 'plan' ? '执行计划' : '模型说明'), text('div', event.text));
    node.append(detail);
  } else {
    node.append(text('div', event.text));
  }
  if (event.kind === 'result') {
    const resultImage = state.images.find(image => image.step === event.index);
    if (resultImage) {
      const link = document.createElement('a');
      link.href = '/image?path=' + encodeURIComponent(resultImage.path);
      link.target = '_blank';
      link.rel = 'noopener';
      const image = document.createElement('img');
      image.src = link.href;
      image.alt = resultImage.title;
      image.className = 'resultimg';
      link.append(image, text('span', '查看结果图 ↗', 'plot-link'));
      node.append(link);
    }
    if (event.attempt) {
      const location = document.createElement('details');
      location.className = 'result-location';
      location.append(text('summary', '文件位置'), text('div', event.attempt, 'path'));
      node.append(location);
    }
  }
  return node;
}

function setStatus(node, content, status) {
  if (node.textContent !== content) node.replaceChildren(text('span', content));
  node.dataset.status = status;
  if (node.classList.contains('status-chip')) node.title = content;
}

function updateControls(connected) {
  const busy = !!state?.busy;
  $('#send').disabled = !connected || sending || !input.value.trim();
  $('#stop').disabled = !connected || !busy;
  $('#dataset').disabled = !connected || busy || savingDataset;
  if (!connected) {
    $('#open-calibration').disabled = true;
    $('#open-circuit').disabled = true;
    $('#reasoning-effort').disabled = true;
  }
}

function renderState() {
  const {hardware, model} = state.discovery;
  if (sessionDirectory !== state.directory) {
    sessionDirectory = state.directory;
    rendered = new Set();
    $('#feed').replaceChildren();
    $('#timeline').replaceChildren(text('p', '运行实验后，结果会出现在这里。', 'empty'));
    selected = state.current_qubit;
  }
  const modelLabel = {configured:'已配置', available:'已连接', unconfigured:'未配置',
                      unreachable:'不可用', missing_key:'缺少密钥'};
  const modelName = model.model || model.label || '模型';
  setStatus($('#model'), (modelLabel[model.status] || model.status) + ' · ' + modelName, model.status);
  setStatus($('#backend'), hardware.synthetic ? '模拟器' : '测控已连接', hardware.synthetic ? 'simulator' : 'available');
  $('#chipname').textContent = hardware.chip;
  $('#chipname').title = hardware.sample_path?.filter(Boolean).join(' / ') || hardware.chip;
  $('#qubit-count').textContent = hardware.qubits.length + ' 个比特';
  const noAcquisition = !hardware.synthetic && !hardware.acquisition_qubits?.length;
  $('#chip-notice').hidden = !noAcquisition;
  if (noAcquisition) $('#chip-notice').textContent = '已读取拓扑，当前样品尚未授权采集。';
  drawChip();
  const current = hardware.qubits.includes(selected) ? selected : state.current_qubit;
  select(current || null, {closePane: false});

  const effort = $('#reasoning-effort');
  if (!savingEffort) {
    effort.disabled = !state.reasoning.configurable;
    effort.value = state.reasoning.effort;
  }
  effort.title = state.reasoning.configurable ? '由模型服务决定可用档位' : '当前模型使用默认档位';
  $('#datapath').textContent = state.session || state.directory;
  if (!savingDataset) $('#dataset').checked = state.generate_training;
  setStatus($('#activity'), state.busy ? '运行中' : '就绪', state.busy ? 'busy' : 'available');
  updateControls(true);
  window.QcalActions?.sync();

  for (const event of state.events) {
    if (rendered.has(event.index)) continue;
    rendered.add(event.index);
    if (event.index === 1 && event.kind === 'status' && event.discovery) continue;
    $('#feed').append(eventNode(event));
    if (['result', 'decision', 'error'].includes(event.kind)) {
      $('#timeline .empty')?.remove();
      const entry = text('button', '', 'entry ' + event.kind);
      entry.type = 'button';
      entry.onclick = () => {
        setPane('', {restoreFocus: false});
        const message = document.getElementById('message-' + event.index);
        message.tabIndex = -1;
        message.focus({preventScroll: true});
        message.scrollIntoView({block: 'nearest'});
      };
      const target = event.qubit || event.analysis?.ideal?.qubit_order?.join(', ');
      entry.append(text('strong', target ? target + ' · ' + eventLabels[event.kind] : eventLabels[event.kind]),
                   text('div', event.text.slice(0, 160)));
      $('#timeline').prepend(entry);
    }
  }
  $('.welcome').hidden = !!$('#feed').childElementCount;
  if (followMessages) scrollToLatest();
}

const messages = $('#messages');
function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}
messages.addEventListener('scroll', () => {
  followMessages = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 90;
}, {passive: true});
new ResizeObserver(() => {
  if (followMessages) scrollToLatest();
}).observe($('#feed'));

let connected = false;
async function refresh() {
  if (refreshPending) return refreshPending;
  refreshPending = (async () => {
    try {
      const response = await fetch('/api/state');
      if (!response.ok) throw Error('连接失败');
      state = await response.json();
      token = state.token;
      renderState();
      connected = true;
    } catch {
      connected = false;
      setStatus($('#activity'), '连接中断', 'error');
      updateControls(false);
    }
  })();
  try { await refreshPending; }
  finally { refreshPending = undefined; }
}

async function send() {
  const draft = input.value;
  let value = draft.trim();
  if (!value || !connected || sending) return;
  if (window.QcalConsole?.localCommand(value)) {
    input.value = '';
    updateControls(connected);
    return;
  }
  if (selected && !value.startsWith('/') && !/q\d+(?:[_-]\d+)?/i.test(value)) {
    value = '对' + selected + '，' + value;
  }
  sending = true;
  updateControls(connected);
  try {
    await post('/api/chat', {text: value, ...(selected && {qubit:selected})});
    if (input.value === draft) input.value = '';
    followMessages = true;
    await refresh();
  } catch (error) {
    toast(error.message);
  } finally {
    sending = false;
    updateControls(connected);
  }
}

$('#send').onclick = send;
input.oninput = () => updateControls(connected);
input.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
};
$('#stop').onclick = () => post('/api/stop', {}).then(refresh).catch(error => toast(error.message));
$('#dataset').onchange = async event => {
  savingDataset = true;
  updateControls(connected);
  try { await post('/api/dataset', {enabled: event.target.checked}); }
  catch (error) { toast(error.message); }
  finally {
    savingDataset = false;
    await refresh();
  }
};
$('#reasoning-effort').onchange = async event => {
  const select = event.target;
  savingEffort = true;
  select.disabled = true;
  try { await post('/api/reasoning', {effort: select.value}); }
  catch (error) { toast(error.message); }
  finally {
    savingEffort = false;
    await refresh();
  }
};
for (const tool of ['s21', 'zpa2d', 'spectroscopy', 'iqraw', 'piamp', 'ramsey', 's21_df', 't1', 'echo']) {
  const button = text('button', tool, 'stage');
  button.type = 'button';
  button.onclick = () => {
    const target = selected || state?.discovery.hardware.qubits[0];
    if (!target) return toast('正在等待可用比特');
    input.value = '对' + target + '做' + tool;
    updateControls(connected);
    setPane('', {restoreFocus: false});
    input.focus();
  };
  $('#shortcuts').append(button);
}
refresh();
setInterval(refresh, 1400);
