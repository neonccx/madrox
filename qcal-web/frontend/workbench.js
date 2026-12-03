(function (root, factory) {
  'use strict';
  const workbench = factory();
  if (typeof module === 'object' && module.exports) module.exports = workbench;
  else {
    root.CalibraWorkbench = workbench;
    workbench.mount(root.document, root);
  }
})(typeof window === 'undefined' ? globalThis : window, function () {
  'use strict';

  const statusLabels = {
    pending_approval: '待你确认', queued: '排队中', running: '运行中',
    stop_requested: '已请求停止', stopped: '已停止', blocked: '受阻',
    completed: '已完成', failed: '失败', interrupted: '已中断'
  };
  const roleLabels = { user: '你', assistant: 'Madrox', tool: '工具回执', system: '系统' };
  const campaignLabels = {
    active_parallel_batch: '当前多路单比特批次', active_fresh_batch: '最近完整批次',
    current_batch: '单比特批次', current_cz_campaign: 'CZ校准任务',
    current_cz_collection: 'CZ采集批次', workbench_cz_batch: 'CZ采集批次'
  };
  const prompts = {
    single: '我想做一次单项 T1 测量。请先询问目标比特与必要参数，检查已有任务，给出待确认计划；确认前不要采集。',
    routes: '请规划四路并行单比特校准，先与我确认每路比特、校准路线和资源占用。避让外部运行批次，生成待确认计划，不要直接启动。',
    results: '请检查已有实验结果，区分已完成、失败和未验证的部分，引用任务回执与结果路径；不要启动新采集。',
    maintenance: '我想在维护模式中诊断代码问题。请先确认问题与复现步骤，仅在独立副本中检查、修改和离线测试，不要自动应用到生产源码。'
  };

  function stringValue(value) {
    if (value == null) return '';
    if (typeof value === 'string') return value;
    return JSON.stringify(value, null, 2);
  }

  function element(document, tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = stringValue(text);
    return node;
  }

  function setText(node, value) {
    const text = stringValue(value);
    if (node.textContent !== text) node.textContent = text;
  }

  function formatTime(value) {
    if (!value) return '';
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? stringValue(value) : date.toLocaleString('zh-CN', { hour12: false });
  }

  function modeDescription(mode) {
    return mode === 'maintenance'
      ? '维护模式：源码修改与离线测试仅在独立副本进行，不会热更新或自动应用到生产源码。'
      : '实验模式：实验计划须由你明确确认后才会启动采集；运行中也可以继续对话。';
  }

  function modelDescription(model) {
    if (!model || !model.status) return '模型 · 状态未知';
    const labels = {
      offline: '离线', native: '原生模式', configured: '已配置', available: '服务报告可用',
      unconfigured: '未配置', unreachable: '不可用', missing_key: '缺少密钥',
      disabled: '已禁用', error: '异常', unavailable: '不可用'
    };
    return (model.label || '模型') + ' · ' + (labels[model.status] || model.status);
  }

  function taskActions(task, chatIds) {
    if (!task || !task.id || !task.chat_id || !chatIds.includes(task.chat_id)) return [];
    if (task.status === 'pending_approval') return ['approve', 'stop'];
    if (['queued', 'running'].includes(task.status)) return ['stop'];
    return [];
  }

  function artifactUrl(path) {
    if (typeof path !== 'string' || !path || /[:\\%?#\u0000-\u001f\u007f]/.test(path) || path.startsWith('/')) return null;
    if (path.split('/').some(part => !part || part === '.' || part === '..')) return null;
    if (!/\.(png|jpe?g|webp|gif)$/i.test(path)) return null;
    return '/api/artifact?path=' + encodeURIComponent(path);
  }

  function toolSummary(message) {
    const name = stringValue(message.text).split('\n', 1)[0].trim();
    return /^[A-Za-z][A-Za-z0-9_.-]{0,79}$/.test(name) ? '工具回执 · ' + name : '工具回执 · 查看原始记录';
  }

  function appendInline(document, parent, text) {
    let cursor = 0;
    for (const match of text.matchAll(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g)) {
      if (match.index > cursor) parent.append(element(document, 'span', '', text.slice(cursor, match.index)));
      const code = match[0].startsWith('`');
      parent.append(element(document, code ? 'code' : 'strong', '', match[0].slice(code ? 1 : 2, code ? -1 : -2)));
      cursor = match.index + match[0].length;
    }
    if (cursor < text.length) parent.append(element(document, 'span', '', text.slice(cursor)));
  }

  function renderAssistantBody(document, body, text) {
    body.replaceChildren();
    let paragraph = [];
    let codeLines = null;
    let list = null;
    function flushParagraph() {
      if (!paragraph.length) return;
      const node = element(document, 'p');
      appendInline(document, node, paragraph.join('\n'));
      body.append(node);
      paragraph = [];
    }
    function flushCode() {
      const pre = element(document, 'pre', 'code-block');
      pre.append(element(document, 'code', '', codeLines.join('\n')));
      body.append(pre);
      codeLines = null;
    }
    for (const line of stringValue(text).split('\n')) {
      if (/^\s*```/.test(line)) {
        flushParagraph();
        list = null;
        if (codeLines) flushCode(); else codeLines = [];
        continue;
      }
      if (codeLines) { codeLines.push(line); continue; }
      const heading = line.match(/^#{1,4}\s+(.+)$/);
      const item = line.match(/^\s*(?:([-*])|\d+[.)])\s+(.+)$/);
      if (heading) {
        flushParagraph();
        list = null;
        const node = element(document, 'h3');
        appendInline(document, node, heading[1]);
        body.append(node);
      } else if (item) {
        flushParagraph();
        const tag = item[1] ? 'ul' : 'ol';
        if (!list || list.tagName.toLowerCase() !== tag) { list = element(document, tag); body.append(list); }
        const node = element(document, 'li');
        appendInline(document, node, item[2]);
        list.append(node);
      } else if (!line.trim()) {
        flushParagraph();
        list = null;
      } else {
        list = null;
        paragraph.push(line);
      }
    }
    flushParagraph();
    if (codeLines) flushCode();
  }

  function renderMessage(document, message) {
    const role = Object.hasOwn(roleLabels, message.role) ? message.role : 'system';
    const node = element(document, 'article', 'message ' + role);
    node.append(element(document, 'span', 'avatar', role === 'user' ? '你' : 'C'));
    const meta = element(document, 'div', 'message-meta');
    meta.append(element(document, 'strong', '', roleLabels[role]), element(document, 'time', '', formatTime(message.time)));
    node.append(meta);
    if (role === 'tool') {
      const details = element(document, 'details', 'tool-receipt');
      details.append(element(document, 'summary', 'tool-summary', toolSummary(message)), element(document, 'pre', 'message-body', message.text));
      node.append(details);
    } else {
      const body = element(document, 'div', 'message-body');
      if (role === 'assistant') renderAssistantBody(document, body, message.text);
      else setText(body, message.text);
      node.append(body);
    }
    return node;
  }

  function renderDetails(document, title, value) {
    const details = element(document, 'details');
    details.append(element(document, 'summary', '', title), element(document, 'pre', '', value));
    return details;
  }

  function renderTask(document, task, chatIds, onAction) {
    const card = element(document, 'article', 'task-card');
    const status = element(document, 'span', 'task-status', Object.hasOwn(statusLabels, task.status) ? statusLabels[task.status] : '未知状态 · ' + stringValue(task.status));
    status.dataset.status = Object.hasOwn(statusLabels, task.status) ? task.status : 'unknown';
    card.append(status, element(document, 'h3', '', task.title || '未命名任务'));
    card.append(element(document, 'p', 'task-meta', stringValue(task.kind || '任务') + ' · ' + task.id));
    card.append(element(document, 'p', 'task-meta', '更新 ' + (formatTime(task.updated_at || task.created_at) || '时间未知')));
    if (task.status === 'pending_approval') card.append(element(document, 'p', 'task-alert', '请先核对以下计划与参数，确认后才会启动任务。'));
    if (task.status === 'stop_requested') card.append(element(document, 'p', 'task-alert', '已请求停止，等待执行器回执；尚未确认停止。'));
    if (task.status === 'interrupted') card.append(element(document, 'p', 'task-alert', '任务已中断，不会自动重放；请在对话中重新规划。'));
    if (task.status === 'blocked') card.append(element(document, 'p', 'task-alert', '任务受阻，执行未派发。请查看事件与错误证据，在对话中重新规划；不会自动重试。'));
    if (task.spec != null) {
      const plan = renderDetails(document, '计划与参数', task.spec);
      plan.open = task.status === 'pending_approval';
      card.append(plan);
    }
    if (Array.isArray(task.events) && task.events.length) {
      const events = element(document, 'details');
      events.append(element(document, 'summary', '', '执行事件 · ' + task.events.length));
      for (const event of task.events) {
        const entry = element(document, 'div', 'event');
        entry.append(element(document, 'time', '', formatTime(event.time)), element(document, 'div', '', event.text));
        events.append(entry);
      }
      card.append(events);
    }
    if (task.result != null) {
      card.append(renderDetails(document, '结果回执', task.result));
      const result = typeof task.result === 'object' ? task.result : {};
      const images = result.images || result.image_paths || result.artifacts || [];
      for (const image of Array.isArray(images) ? images : []) {
        const path = typeof image === 'string' ? image : image && image.path;
        const url = artifactUrl(path);
        if (!url) continue;
        const link = element(document, 'a', 'artifact-link', '查看结果图 ↗');
        link.href = url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        const preview = element(document, 'img', 'artifact-image');
        preview.alt = (image && image.title) || '任务结果图';
        preview.loading = 'lazy';
        preview.referrerPolicy = 'no-referrer';
        preview.src = url;
        preview.addEventListener('error', () => {
          preview.hidden = true;
          setText(link, '结果图暂不可用；查看结果回执中的路径');
          link.removeAttribute('href');
        });
        link.append(preview);
        card.append(link);
      }
    }
    if (task.error) card.append(element(document, 'p', 'task-error', task.error));
    const actions = taskActions(task, chatIds);
    if (actions.length) {
      const controls = element(document, 'div', 'task-actions');
      for (const action of actions) {
        const button = element(document, 'button', 'button ' + action, action === 'approve' ? '确认计划并启动' : task.status === 'pending_approval' ? '取消计划' : '请求停止');
        button.type = 'button';
        button.dataset.action = action;
        button.addEventListener('click', () => onAction(action));
        controls.append(button);
      }
      card.append(controls);
    }
    return card;
  }

  function renderExternal(document, campaign) {
    const data = campaign && typeof campaign === 'object' ? campaign : { title: stringValue(campaign) };
    const card = element(document, 'article', 'external-card');
    const title = Object.hasOwn(campaignLabels, data.kind) ? campaignLabels[data.kind] : data.title || data.name || data.id || '外部批次';
    card.append(element(document, 'h3', '', title));
    const status = Object.hasOwn(statusLabels, data.status) ? statusLabels[data.status] : ['unknown', 'unresolved'].includes(data.status) ? '状态待核对' : stringValue(data.status || '状态待核对');
    card.append(element(document, 'p', '', status + ' · 只读，不停止或接管'));
    if (data.pointer || data.path || data.directory) card.append(renderDetails(document, '查看批次证据', (data.pointer || data.path || data.directory) + '\n\n' + stringValue(data)));
    return card;
  }

  function createApi(fetcher, getToken) {
    const writePaths = new Set(['/api/chats', '/api/chat', '/api/mode', '/api/task-action']);
    return async function request(path, body) {
      const write = body !== undefined;
      if ((!write && path !== '/api/state') || (write && !writePaths.has(path))) throw Error('不支持的工作台接口');
      const token = getToken();
      if (write && !token) throw Error('尚未获得有效状态，请先刷新后再操作。');
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 15000);
      try {
        const headers = { Accept: 'application/json' };
        if (token) headers['X-Qcal-Token'] = token;
        if (write) headers['Content-Type'] = 'application/json';
        const response = await fetcher(path, {
          method: write ? 'POST' : 'GET', headers, credentials: 'same-origin',
          redirect: 'error', cache: 'no-store', signal: controller.signal,
          ...(write ? { body: JSON.stringify(body) } : {})
        });
        let data;
        try { data = await response.json(); } catch (error) {
          if (response.ok && response.status !== 202 && response.status !== 204) throw Error('接口返回了无效 JSON（HTTP ' + response.status + '）。');
        }
        if (!response.ok) throw Error('HTTP ' + response.status + ' · ' + (stringValue(data && (data.error || data.message)) || '请求失败'));
        return data;
      } catch (error) {
        if (error.name === 'AbortError') throw Error(write ? '请求超时，提交结果未知；请先刷新确认，避免重复提交。' : '读取状态超时。');
        throw error;
      } finally {
        clearTimeout(timeout);
      }
    };
  }

  function createPoller(read, onState, onError, schedule = setTimeout, cancel = clearTimeout) {
    let inFlight = null;
    let repeat = false;
    let timer = null;
    let stopped = false;
    const poller = {
      refresh() {
        if (stopped) return Promise.resolve();
        if (timer !== null) cancel(timer);
        timer = null;
        if (inFlight) {
          repeat = true;
          return inFlight;
        }
        inFlight = (async () => {
          do {
            repeat = false;
            try {
              const state = await read();
              if (!stopped) onState(state);
            } catch (error) {
              if (!stopped) onError(error);
            }
          } while (repeat && !stopped);
        })().finally(() => {
          inFlight = null;
          if (!stopped) timer = schedule(() => poller.refresh(), 1400);
        });
        return inFlight;
      },
      stop() {
        stopped = true;
        if (timer !== null) cancel(timer);
      }
    };
    return poller;
  }

  function validState(state) {
    return state && Array.isArray(state.chats) && Array.isArray(state.tasks)
      && state.chats.every(chat => chat && typeof chat.id === 'string'
        && ['experiment', 'maintenance'].includes(chat.mode) && typeof chat.busy === 'boolean'
        && Array.isArray(chat.messages) && chat.messages.every(message => message
          && typeof message.id === 'string' && typeof message.role === 'string' && typeof message.text === 'string'))
      && state.tasks.every(task => task && typeof task.id === 'string' && typeof task.chat_id === 'string'
        && typeof task.status === 'string' && Array.isArray(task.events) && task.events.every(event => event && typeof event.text === 'string'))
      && state.external && typeof state.external.busy === 'boolean'
      && Array.isArray(state.external.reasons) && Array.isArray(state.external.campaigns)
      && state.model && typeof state.model.status === 'string'
      && state.capabilities && typeof state.capabilities === 'object' && !Array.isArray(state.capabilities)
      && typeof state.token === 'string';
  }

  function mount(document, environment) {
    const byId = id => document.getElementById(id);
    let state = { chats: [], tasks: [], external: {}, model: {}, capabilities: {} };
    let token = '';
    let stale = true;
    let selectedId = '';
    let renderedChat = null;
    let taskSignature = '';
    let externalSignature = '';
    let lastSync = '';
    const drafts = new Map();
    const scrollPositions = new Map();
    const sending = new Set();
    const pendingTasks = new Set();
    let creating = false;
    let changingMode = false;
    let dialogChatId = '';
    const messageNodes = new Map();
    const chatNodes = new Map();
    const input = byId('message-input');
    const messages = byId('messages');
    const api = createApi(environment.fetch.bind(environment), () => token);

    try { selectedId = environment.localStorage.getItem('calibra.workbench.selectedChat') || ''; } catch (error) { selectedId = ''; }

    function activeChat() { return state.chats.find(chat => chat.id === selectedId); }
    function hasSelection(node) {
      const selection = environment.getSelection();
      return selection && !selection.isCollapsed && (node.contains(selection.anchorNode) || node.contains(selection.focusNode));
    }
    function showError(error) {
      setText(byId('api-error-text'), error.message || stringValue(error));
      byId('api-error').hidden = false;
    }
    function clearError() { byId('api-error').hidden = true; }
    function saveSelected() {
      try { environment.localStorage.setItem('calibra.workbench.selectedChat', selectedId); } catch (error) { return; }
    }
    function setPanel(panel) {
      byId('workspace').dataset.panel = panel;
      for (const button of document.querySelectorAll('[data-panel]')) {
        if (button.tagName === 'BUTTON') button.setAttribute('aria-pressed', String(button.dataset.panel === panel));
      }
    }
    function updateControls() {
      const chat = activeChat();
      byId('send-message').disabled = stale || !token || sending.has(selectedId) || !input.value.trim() || input.value.length > 16000 || creating;
      setText(byId('send-message'), sending.has(selectedId) ? '提交中…' : '发送 ↑');
      byId('new-chat').disabled = stale || !token || creating;
      byId('mode-toggle').disabled = stale || !token || !chat || changingMode;
      byId('confirm-mode').disabled = stale || changingMode || !chat || chat.id !== dialogChatId;
      for (const card of byId('task-list').children) {
        for (const button of card.querySelectorAll('button')) button.disabled = stale || !token || pendingTasks.has(card.dataset.taskId);
      }
      setText(byId('composer-hint'), input.value.length > 16000 ? '消息上限 16000 字符，请精简后发送' : stale ? '状态未同步 · 草稿保留，可继续编辑' : chat && chat.busy ? '助手处理中，仍可发送补充信息' : 'Enter 发送 · Shift + Enter 换行');
    }
    function selectChat(id, openPanel = true) {
      if (id === selectedId && renderedChat !== null) {
        if (openPanel) setPanel('chat');
        return;
      }
      drafts.set(selectedId, { text: input.value, start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection });
      scrollPositions.set(selectedId, { top: messages.scrollTop, follow: nearBottom() });
      selectedId = id;
      saveSelected();
      const draft = drafts.get(id) || { text: '', start: 0, end: 0 };
      input.value = draft.text;
      input.setSelectionRange(draft.start, draft.end, draft.direction);
      render();
      if (openPanel) setPanel('chat');
    }
    function nearBottom() { return messages.scrollHeight - messages.scrollTop - messages.clientHeight < 65; }
    function updateLatestButton() { byId('jump-latest').hidden = nearBottom() || !messageNodes.size; }

    function renderChats() {
      const list = byId('chat-list');
      if (chatNodes.size === 0) list.replaceChildren();
      const ids = new Set(state.chats.map(chat => chat.id));
      for (const [id, node] of chatNodes) {
        if (!ids.has(id)) { node.remove(); chatNodes.delete(id); }
      }
      state.chats.forEach((chat, index) => {
        let row = chatNodes.get(chat.id);
        if (!row) {
          row = element(document, 'button', 'chat-item');
          row.type = 'button';
          row.append(element(document, 'strong'), element(document, 'small'));
          row.addEventListener('click', () => selectChat(chat.id));
          chatNodes.set(chat.id, row);
        }
        setText(row.children[0], chat.title || '新对话');
        setText(row.children[1], (chat.mode === 'maintenance' ? '维护副本' : '实验模式') + (chat.busy ? ' · 助手处理中' : ' · 已保存对话'));
        row.setAttribute('aria-current', String(chat.id === selectedId));
        if (list.children[index] !== row) list.insertBefore(row, list.children[index] || null);
      });
      if (!state.chats.length) list.append(element(document, 'p', 'empty', '还没有对话。新建一段对话，开始规划实验。'));
      setText(byId('chat-count'), state.chats.length);
    }

    function renderMessages(chat) {
      const changedChat = renderedChat !== selectedId;
      const follow = nearBottom();
      const top = messages.scrollTop;
      const list = byId('message-list');
      if (changedChat) { list.replaceChildren(); messageNodes.clear(); renderedChat = selectedId; }
      const entries = chat && Array.isArray(chat.messages) ? chat.messages : [];
      const ids = new Set(entries.map(message => message.id));
      for (const [id, record] of messageNodes) {
        if (!ids.has(id) && !hasSelection(record.node)) { record.node.remove(); messageNodes.delete(id); }
      }
      entries.forEach((message, index) => {
        let record = messageNodes.get(message.id);
        if (!record) {
          record = { node: renderMessage(document, message), signature: JSON.stringify(message) };
          messageNodes.set(message.id, record);
        } else if (record.signature !== JSON.stringify(message) && !hasSelection(record.node)) {
          const body = record.node.querySelector('.message-body');
          if (message.role === 'assistant') renderAssistantBody(document, body, message.text);
          else setText(body, message.text);
          const summary = record.node.querySelector('.tool-summary');
          if (summary) setText(summary, toolSummary(message));
          setText(record.node.querySelector('time'), formatTime(message.time));
          record.signature = JSON.stringify(message);
        }
        if (list.children[index] !== record.node) list.insertBefore(record.node, list.children[index] || null);
      });
      byId('welcome').hidden = entries.length > 0;
      byId('thinking').hidden = !(chat && chat.busy);
      const saved = scrollPositions.get(selectedId);
      const shouldFollow = changedChat ? !saved || saved.follow : follow;
      if (shouldFollow && !hasSelection(messages)) messages.scrollTop = messages.scrollHeight;
      else messages.scrollTop = changedChat && saved ? saved.top : top;
      updateLatestButton();
    }

    function renderTasks() {
      const tasks = state.tasks.filter(task => task.chat_id === selectedId);
      setText(byId('task-count'), tasks.length);
      const signature = JSON.stringify(tasks);
      const list = byId('task-list');
      if (signature === taskSignature || hasSelection(list)) return;
      const openDetails = new Map();
      for (const card of list.children) openDetails.set(card.dataset.taskId, Array.from(card.querySelectorAll('details')).map(details => details.open));
      const scroll = byId('tasks-heading').closest('aside').scrollTop;
      list.replaceChildren();
      for (const task of tasks) {
        const card = renderTask(document, task, state.chats.map(chat => chat.id), action => taskAction(task.id, action));
        card.dataset.taskId = task.id;
        const saved = openDetails.get(task.id);
        if (saved) Array.from(card.querySelectorAll('details')).forEach((details, index) => { if (saved[index] !== undefined) details.open = saved[index]; });
        list.append(card);
      }
      if (!tasks.length) list.append(element(document, 'p', 'empty', '还没有任务。让助手先制定计划，确认后再执行。'));
      byId('tasks-heading').closest('aside').scrollTop = scroll;
      taskSignature = signature;
    }

    function renderExternalState() {
      const external = state.external || {};
      const signature = JSON.stringify(external);
      const list = byId('external-list');
      if (signature === externalSignature || hasSelection(list) || hasSelection(byId('external-reasons'))) return;
      const inflight = (external.reasons || []).some(reason => /(?:hardware|gate)_inflight/i.test(stringValue(reason)));
      setText(byId('external-status'), external.busy
        ? inflight ? '在途采集状态待核对，已阻止新真机任务。' : '占用中，已阻止新真机任务。'
        : '服务当前未报告外部占用；不代表硬件预检通过。');
      byId('external-status').dataset.busy = String(Boolean(external.busy));
      const reasons = byId('external-reasons');
      reasons.replaceChildren();
      if ((external.reasons || []).length) reasons.append(renderDetails(document, '查看占用依据 · ' + external.reasons.length, external.reasons));
      list.replaceChildren();
      for (const campaign of external.campaigns || []) list.append(renderExternal(document, campaign));
      if (!(external.campaigns || []).length) list.append(element(document, 'p', 'empty', external.busy ? '未提供批次明细，以占用原因与执行器预检为准。' : '暂无服务报告的外部批次。'));
      externalSignature = signature;
    }

    function render() {
      const chat = activeChat();
      const mode = chat && chat.mode === 'maintenance' ? 'maintenance' : 'experiment';
      document.body.classList.toggle('maintenance', mode === 'maintenance');
      setText(byId('chat-title'), chat ? chat.title || '新对话' : '从一个问题开始');
      setText(byId('chat-activity'), chat && chat.busy ? '助手正在处理 · 实验运行时仍可继续对话' : '实验任务独立运行 · 对话随时继续');
      setText(byId('mode-toggle'), mode === 'maintenance' ? '返回实验模式' : '切换到维护模式');
      setText(byId('mode-badge'), mode === 'maintenance' ? '维护模式 · 独立副本' : '实验模式');
      setText(byId('mode-description'), modeDescription(mode));
      setText(byId('model-status'), modelDescription(state.model));
      byId('model-status').dataset.status = state.model && state.model.status || 'unknown';
      setText(byId('capabilities'), Object.keys(state.capabilities || {}).length ? stringValue(state.capabilities) : '服务未报告能力信息。');
      renderChats();
      renderMessages(chat);
      renderTasks();
      renderExternalState();
      updateControls();
    }

    const poller = createPoller(() => api('/api/state'), next => {
      if (!validState(next)) throw Error('状态格式不符合工作台契约。');
      state = next;
      token = next.token;
      stale = false;
      lastSync = new Date().toLocaleTimeString('zh-CN', { hour12: false });
      byId('poll-warning').hidden = true;
      setText(byId('sync-status'), '已同步 ' + lastSync);
      if (!state.chats.some(chat => chat.id === selectedId)) selectChat(state.chats[0] ? state.chats[0].id : '', false);
      render();
    }, error => {
      stale = true;
      setText(byId('poll-warning'), '状态同步失败 · ' + error.message + ' 已保留上次数据与草稿，当前状态可能过期。');
      byId('poll-warning').hidden = false;
      setText(byId('sync-status'), lastSync ? '数据过期 · 上次 ' + lastSync : '尚未同步 · 将自动重试');
      updateControls();
    });

    async function createChat() {
      if (creating || stale) return;
      creating = true;
      updateControls();
      clearError();
      try {
        const chat = await api('/api/chats', { mode: 'experiment' });
        if (!chat || !chat.id) throw Error('新建对话回执缺少 ID，请刷新确认。');
        state.chats.push(chat);
        selectChat(chat.id);
        await poller.refresh();
        input.focus();
      } catch (error) { showError(error); }
      finally { creating = false; updateControls(); }
    }

    async function send(event) {
      event.preventDefault();
      const text = input.value;
      if (text.length > 16000) { showError(Error('消息不能超过 16000 字符；草稿已保留，请精简后发送。')); return; }
      if (!text.trim() || stale || creating || sending.has(selectedId)) return;
      let chatId = selectedId;
      sending.add(chatId);
      updateControls();
      clearError();
      try {
        if (!activeChat()) {
          creating = true;
          const chat = await api('/api/chats', { mode: 'experiment' });
          if (!chat || !chat.id) throw Error('新建对话回执缺少 ID，请刷新确认。');
          const currentDraft = { text: input.value, start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection };
          state.chats.push(chat);
          drafts.set(chat.id, currentDraft);
          selectChat(chat.id, false);
          sending.delete(chatId);
          chatId = chat.id;
          sending.add(chatId);
        }
        await api('/api/chat', { chat_id: chatId, text: text.trim() });
        const saved = drafts.get(chatId);
        if (saved && saved.text === text) drafts.set(chatId, { text: '', start: 0, end: 0 });
        if (selectedId === chatId && input.value === text) input.value = '';
        await poller.refresh();
      } catch (error) { showError(error); }
      finally { sending.delete(chatId); creating = false; updateControls(); }
    }

    async function setMode(chatId, mode) {
      if (stale || changingMode || !state.chats.some(chat => chat.id === chatId)) return;
      changingMode = true;
      clearError();
      updateControls();
      try {
        await api('/api/mode', { chat_id: chatId, mode });
        byId('mode-dialog').close();
        await poller.refresh();
      } catch (error) { showError(error); byId('mode-dialog').close(); }
      finally { changingMode = false; updateControls(); }
    }

    async function taskAction(taskId, action) {
      const task = state.tasks.find(entry => entry.id === taskId);
      if (stale || pendingTasks.has(taskId) || !taskActions(task, state.chats.map(chat => chat.id)).includes(action)) return;
      pendingTasks.add(taskId);
      clearError();
      updateControls();
      try {
        await api('/api/task-action', { task_id: taskId, action });
        await poller.refresh();
      } catch (error) { showError(error); }
      finally { pendingTasks.delete(taskId); updateControls(); }
    }

    byId('composer').addEventListener('submit', send);
    input.addEventListener('input', () => {
      drafts.set(selectedId, { text: input.value, start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection });
      updateControls();
    });
    input.addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); byId('composer').requestSubmit(); }
    });
    byId('new-chat').addEventListener('click', createChat);
    byId('mode-toggle').addEventListener('click', () => {
      const chat = activeChat();
      if (!chat || stale || changingMode) return;
      if (chat.mode === 'maintenance') setMode(chat.id, 'experiment');
      else { dialogChatId = chat.id; updateControls(); byId('mode-dialog').showModal(); }
    });
    byId('confirm-mode').addEventListener('click', () => { if (selectedId === dialogChatId) setMode(dialogChatId, 'maintenance'); });
    byId('cancel-mode').addEventListener('click', () => byId('mode-dialog').close());
    byId('dismiss-error').addEventListener('click', clearError);
    byId('refresh-state').addEventListener('click', () => poller.refresh());
    byId('jump-latest').addEventListener('click', () => { messages.scrollTop = messages.scrollHeight; updateLatestButton(); });
    messages.addEventListener('scroll', updateLatestButton);
    for (const button of document.querySelectorAll('button[data-panel]')) button.addEventListener('click', () => setPanel(button.dataset.panel));
    for (const button of document.querySelectorAll('[data-prompt]')) button.addEventListener('click', () => {
      input.value = prompts[button.dataset.prompt];
      input.dispatchEvent(new environment.Event('input'));
      input.focus();
    });
    document.addEventListener('visibilitychange', () => { if (!document.hidden) poller.refresh(); });
    document.addEventListener('selectionchange', () => { if (!hasSelection(messages)) renderMessages(activeChat()); });
    environment.addEventListener('pagehide', () => poller.stop());
    poller.refresh();
    return { refresh: () => poller.refresh(), stop: () => poller.stop() };
  }

  return { artifactUrl, createApi, createPoller, modeDescription, modelDescription, renderMessage, renderTask, renderExternal, taskActions, mount };
});
