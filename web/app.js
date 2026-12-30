/* KAIRO 7.1 — product client. Vanilla JS, no build step, no framework.
   Created by TAVEN STUDIOS. Every control below is wired to a real API route. */
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

const state = {
  user: null, session: null, models: [], activeModel: '',
  conversation: null, conversations: [], project: '',
  mode: 'agent', streaming: false, controller: null,
  steps: new Map(), view: 'chat', projectDetail: null, pollTimer: null,
};

/* ------------------------------------------------------------------ helpers */
function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function toast(msg, ms = 3200) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add('hidden'), ms);
}
/* Session token kept in localStorage. Cookies are the primary mechanism, but they are
   blocked inside third-party iframes and under strict privacy settings — the bearer
   header keeps sign-in working there. */
const TOKEN_KEY = 'kairo.session';
function readToken() { try { return localStorage.getItem(TOKEN_KEY) || ''; } catch (_) { return ''; } }
function writeToken(t) {
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch (_) {}
}

async function api(path, opts = {}) {
  const headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
  const tok = readToken();
  if (tok) headers.Authorization = `Bearer ${tok}`;
  const res = await fetch(path, { credentials: 'same-origin', ...opts, headers });
  if (res.status === 401) {
    if (path !== '/api/auth/login') writeToken('');
    showAuth();
    throw new Error('not authenticated');
  }
  const ct = res.headers.get('content-type') || '';
  const body = ct.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = (body && body.detail) ? body.detail : (typeof body === 'string' ? body : 'request failed');
    throw new Error(detail);
  }
  return body;
}
function fmtBytes(n) {
  if (!n) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB', 'TB']; let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}
function relTime(iso) {
  if (!iso) return '';
  const d = (Date.now() - new Date(iso).getTime()) / 1000;
  if (d < 60) return 'just now';
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  return `${Math.floor(d / 86400)}d ago`;
}

/* ---------------------------------------------------------------- auth flow */
function showAuth() { $('#auth').classList.remove('hidden'); $('#shell').classList.add('hidden'); }
function showShell() { $('#auth').classList.add('hidden'); $('#shell').classList.remove('hidden'); }

$('#login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const err = $('#auth-error');
  const btn = $('#login-btn');
  const label = btn ? btn.textContent : '';
  err.classList.add('hidden');
  if (btn) { btn.disabled = true; btn.textContent = 'Unlocking…'; }
  try {
    let res;
    try {
      res = await fetch('/api/auth/login', {
        method: 'POST', credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: $('#api-key').value.trim() }),
      });
    } catch (netErr) {
      throw new Error('Cannot reach KAIRO — the server may still be starting.');
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `sign-in failed (HTTP ${res.status})`);
    if (body.token) writeToken(body.token);
    const ok = await boot();
    if (!ok) {
      throw new Error('The key was accepted, but the session did not stick. '
        + 'Allow cookies or site storage for this page and try again.');
    }
  } catch (ex) {
    err.textContent = ex.message;
    err.classList.remove('hidden');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = label; }
  }
});
$('#logout').addEventListener('click', async () => {
  try { await api('/api/auth/logout', { method: 'POST' }); } catch (_) {}
  writeToken('');
  location.reload();
});

/* ------------------------------------------------------------------ booting */
async function boot() {
  let session;
  try { session = await api('/api/session'); } catch (_) { showAuth(); return false; }
  state.session = session;
  state.user = session.user;
  state.models = session.models;
  state.activeModel = session.active_model;
  showShell();
  $('#who').textContent = `${session.user.name} · ${session.user.role}`;
  const open = $('#auth-mode');
  if (open) open.classList.toggle('hidden', session.auth !== 'open');
  renderModelChip();
  await loadProjects();
  await ensureConversation();
  switchView('chat');
  return true;
}
function renderModelChip() {
  const m = state.models.find(x => x.id === state.activeModel) || state.models[0] || {};
  $('#model-name').textContent = m.label || m.id || 'no model';
  $('#model-dot').className = 'dot' + (m.available ? '' : ' off');
  const b = $('#tier-badge');
  const tier = m.tier || 'demo';
  b.textContent = tier;
  b.className = 'badge ' + tier;
  b.title = ({
    demo: 'Demo-tier checkpoint: verifies the pipeline, is not instruction-capable.',
    unverified: 'Real model present, but it has not passed the capability battery yet.',
    capable: 'Passed the capability battery: instruction-following and tool selection measured.',
  })[tier] || tier;
}
$('#model-chip').addEventListener('click', () => switchView('system'));

/* -------------------------------------------------------------------- views */
function switchView(view) {
  state.view = view;
  $$('.view').forEach(v => v.classList.toggle('active', v.id === `view-${view}`));
  $$('.nav-item,.mnav').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  $('#sidebar').classList.remove('open');
  if (view === 'projects') loadProjects();
  if (view === 'memory') loadMemory();
  if (view === 'lab') loadLab();
  if (view === 'system') loadSystem();
}
$$('.nav-item,.mnav').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
$('#nav-toggle').addEventListener('click', () => $('#sidebar').classList.toggle('open'));

/* -------------------------------------------------------------- conversations */
async function ensureConversation() {
  const data = await api('/api/conversations');
  state.conversations = data.conversations;
  if (data.conversations.length && !state.conversation) {
    state.conversation = data.conversations[0].id;
    await loadThread();
  } else if (!data.conversations.length) {
    const c = await api('/api/conversations', { method: 'POST', body: JSON.stringify({ title: 'New session' }) });
    state.conversation = c.id;
    state.conversations = [c];
  }
}
async function newConversation() {
  const c = await api('/api/conversations', { method: 'POST', body: JSON.stringify({ title: 'New session' }) });
  state.conversation = c.id;
  state.conversations.unshift(c);
  $('#thread').innerHTML = '';
  renderEmptyState();
}
async function loadThread() {
  if (!state.conversation) return;
  const data = await api(`/api/conversations/${state.conversation}/messages`);
  const thread = $('#thread');
  thread.innerHTML = '';
  if (!data.messages.length) { renderEmptyState(); return; }
  data.messages.forEach(m => addBubble(m.role === 'user' ? 'user' : 'agent', m.content,
    m.meta && m.meta.mode === 'agent' ? 'agent turn' : ''));
  thread.scrollTop = thread.scrollHeight;
}
function renderEmptyState() {
  const thread = $('#thread');
  if (thread.children.length) return;
  thread.innerHTML = `
    <div class="empty-state" id="chat-empty">
      <div class="hero-mark">KAIRO <span class="ver">7.1</span></div>
      <p class="muted">Tell KAIRO what to build. In Agent mode it creates real projects, runs
        them, tests them and gives you a live preview.</p>
      <div class="suggestions">
        <button data-suggest="Build me a landing page for a coffee subscription service">Build a landing page</button>
        <button data-suggest="Make a playable browser game and start the preview">Make a playable game</button>
        <button data-suggest="Build a Python CLI tool that analyses a text file and test it">Build a tested Python CLI</button>
        <button data-suggest="Create an API service with a small frontend and run the tests">Create an API service</button>
      </div>
    </div>`;
  $$('[data-suggest]').forEach(b => b.addEventListener('click', () => {
    $('#prompt').value = b.dataset.suggest;
    autosize();
    $('#prompt').focus();
  }));
}
$$('[data-suggest]').forEach(b => b.addEventListener('click', () => {
  $('#prompt').value = b.dataset.suggest; autosize(); $('#prompt').focus();
}));

/* ------------------------------------------------------------------- bubbles */
function addBubble(kind, text, meta = '') {
  const el = document.createElement('div');
  el.className = `msg ${kind}`;
  el.innerHTML = `<div class="avatar">${kind === 'user' ? 'YOU' : 'K'}</div>
    <div class="bubble"><span class="body-text"></span>${meta ? `<div class="meta">${esc(meta)}</div>` : ''}</div>`;
  const bodyEl = el.querySelector('.body-text');
  bodyEl.textContent = text || '';
  $('#thread').appendChild(el);
  $('#thread').scrollTop = $('#thread').scrollHeight;
  return bodyEl;
}

/* ---------------------------------------------------------------- composer UI */
function autosize() {
  const t = $('#prompt');
  t.style.height = 'auto';
  t.style.height = Math.min(t.scrollHeight, 180) + 'px';
}
$('#prompt').addEventListener('input', autosize);
$('#prompt').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && window.innerWidth > 700) {
    e.preventDefault(); $('#composer').requestSubmit();
  }
});
$$('.mode').forEach(b => b.addEventListener('click', () => {
  state.mode = b.dataset.mode;
  $$('.mode').forEach(x => x.classList.toggle('active', x === b));
  $('#composer-hint').textContent = state.mode === 'agent'
    ? 'Agent mode executes real tools in an isolated workspace.'
    : 'Chat mode answers from the active model and your memory.';
}));

/* -------------------------------------------------------------- agent turn */
$('#composer').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (state.streaming) return;
  const text = $('#prompt').value.trim();
  if (!text) return;
  if (!state.conversation) await ensureConversation();

  const empty = $('#chat-empty'); if (empty) empty.remove();
  $('#prompt').value = ''; autosize();
  addBubble('user', text);
  const agentBody = addBubble('agent', '', state.mode === 'agent' ? 'agent turn' : '');
  agentBody.parentElement.classList.add('typing');

  setStreaming(true);
  resetRunPanel();

  const payload = {
    conversation_id: state.conversation,
    text, mode: state.mode,
    project_id: state.project || '',
    model_id: state.activeModel || '',
  };
  let buffer = '';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin', body: JSON.stringify(payload),
    });
    if (res.status === 401) { showAuth(); return; }
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let pending = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += dec.decode(value, { stream: true });
      const frames = pending.split('\n\n');
      pending = frames.pop() || '';
      for (const frame of frames) {
        const line = frame.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        let ev; try { ev = JSON.parse(line.slice(6)); } catch (_) { continue; }
        handleEvent(ev, agentBody, (t) => { buffer += t; });
      }
    }
  } catch (ex) {
    agentBody.textContent = (agentBody.textContent || '') + `\n[stream error: ${ex.message}]`;
  } finally {
    agentBody.parentElement.classList.remove('typing');
    setStreaming(false);
    if (!agentBody.textContent) agentBody.textContent = buffer || '(no output)';
    $('#thread').scrollTop = $('#thread').scrollHeight;
    loadProjects();
  }
});
function setStreaming(on) {
  state.streaming = on;
  $('#send-btn').disabled = on;
  $('#send-btn').textContent = on ? 'Working…' : 'Send';
  $('#stop-btn').classList.toggle('hidden', !on);
  $('#run-state').textContent = on ? 'running' : 'idle';
}
$('#stop-btn').addEventListener('click', async () => {
  if (!state.conversation) return;
  try { await api(`/api/chat/cancel?conversation_id=${encodeURIComponent(state.conversation)}`, { method: 'POST' }); toast('Cancellation requested'); }
  catch (e) { toast(e.message); }
});

/* ------------------------------------------------------------- event router */
function handleEvent(ev, bodyEl, addToken) {
  switch (ev.type) {
    case 'open': break;
    case 'model': renderModelChip(); break;
    case 'intent':
      $('#run-state').textContent = ev.intent?.kind?.replace(/_/g, ' ') || 'planning';
      break;
    case 'token': addToken(ev.text); bodyEl.textContent += ev.text; scrollThread(); break;
    case 'notice':
      appendNote(bodyEl, ev.message, ev.level);
      break;
    case 'memory':
      if (ev.used?.length) appendNote(bodyEl, `recalled ${ev.used.length} memory item(s)`, 'info');
      break;
    case 'plan': renderPlan(ev.plan, ev.progress); break;
    case 'step_start': upsertStep(ev); break;
    case 'step_done': finishStep(ev); break;
    case 'repair': appendNote(bodyEl, `repair: ${ev.diagnosis}`, 'warn'); break;
    case 'exec': case 'test': case 'project': case 'packages': case 'research':
      addToolChip(bodyEl, ev); break;
    case 'preview':
      if (ev.status === 'running') showPreview(ev.url);
      else if (ev.error) appendNote(bodyEl, `preview failed: ${ev.error}`, 'warn');
      break;
    case 'approval_required': renderApproval(ev); break;
    case 'plan_complete':
      renderPlan(ev.plan, ev.progress);
      renderVerification(ev.verification);
      $('#run-state').textContent = ev.verification?.state || 'done';
      break;
    case 'synthesizing': appendNote(bodyEl, 'composing report from verified evidence…', 'info'); break;
    case 'final':
      if (ev.text) { addToken(ev.text); bodyEl.textContent = ev.text; }
      if (ev.verification) renderVerification(ev.verification);
      if (ev.preview?.url) showPreview(ev.preview.url);
      scrollThread(); break;
    case 'cancelled': appendNote(bodyEl, 'turn cancelled', 'warn'); break;
    case 'error': appendNote(bodyEl, `error: ${ev.message}`, 'error'); break;
    case 'done': break;
    default: if (ev.type && ev.type !== 'keep-alive') console.debug('event', ev);
  }
}
function scrollThread() {
  const t = $('#thread');
  if (t.scrollHeight - t.scrollTop - t.clientHeight < 220) t.scrollTop = t.scrollHeight;
}
function appendNote(bodyEl, text, level = 'info') {
  const colors = { info: 'var(--muted)', warn: 'var(--warn)', error: 'var(--danger)' };
  const note = document.createElement('div');
  note.style.cssText = `margin-top:8px;font-size:12.5px;color:${colors[level] || colors.info};border-left:2px solid ${colors[level] || colors.info};padding-left:8px;white-space:pre-wrap`;
  note.textContent = text;
  bodyEl.parentElement.appendChild(note);
  scrollThread();
}
function addToolChip(bodyEl, ev) {
  const ok = ev.ok !== false;
  const label = ev.tool || ev.type;
  const chip = document.createElement('span');
  chip.className = `toolchip ${ok ? 'ok' : 'bad'}`;
  chip.textContent = `${ok ? '✓' : '✗'} ${label}${ev.duration ? ` ${ev.duration}s` : ''}`;
  let wrap = bodyEl.parentElement.querySelector('.chips');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.className = 'chips';
    wrap.style.marginTop = '8px';
    bodyEl.parentElement.appendChild(wrap);
  }
  wrap.appendChild(chip);
}

/* --------------------------------------------------------------- run panel */
function resetRunPanel() {
  state.steps.clear();
  $('#steps').innerHTML = '';
  $('#plan-progress').classList.add('hidden');
  $('#verification').classList.add('hidden');
  $('#run-state').textContent = 'planning';
}
function renderPlan(plan, progress) {
  if (!plan) return;
  state.steps.clear();
  $('#steps').innerHTML = '';
  (plan.steps || []).forEach(s => upsertStep({ id: s.id, title: s.title, why: s.why, tool: s.tool }));
  const note = document.createElement('div');
  note.className = 'fineprint';
  note.style.margin = '6px 0';
  note.textContent = plan.source === 'model'
    ? 'Plan authored by the attached model (schema-validated).'
    : 'Plan from KAIRO\'s deterministic recipe engine.';
  $('#steps').appendChild(note);
  updateProgress(progress || { done: 0, total: (plan.steps || []).length });
}
function upsertStep(ev) {
  let el = state.steps.get(ev.id);
  if (!el) {
    el = document.createElement('div');
    el.className = 'step';
    el.innerHTML = `<div class="st">•</div><div><div class="title"></div><div class="why"></div>
      <pre class="out hidden"></pre></div>`;
    $('#steps').appendChild(el);
    state.steps.set(ev.id, el);
  }
  el.className = 'step ' + (ev.status || 'running');
  el.querySelector('.title').textContent = ev.title || ev.tool || ev.id;
  const why = ev.why || (ev.tool ? `tool: ${ev.tool}` : '');
  el.querySelector('.why').textContent = why;
  el.querySelector('.st').textContent = '◐';
}
function finishStep(ev) {
  const el = state.steps.get(ev.id);
  if (!el) return;
  el.className = 'step ' + (ev.ok ? 'done' : 'failed');
  el.querySelector('.st').textContent = ev.ok ? '✓' : '✗';
  if (ev.output) {
    const out = el.querySelector('.out');
    out.classList.remove('hidden');
    out.textContent = ev.output.slice(0, 900);
  }
  if (ev.artifacts?.length) {
    const a = ev.artifacts.filter(x => x.kind === 'preview')[0];
    if (a) showPreview(a.path);
  }
  if (ev.progress) updateProgress(ev.progress);
}
function updateProgress(p) {
  if (!p || !p.total) return;
  $('#plan-progress').classList.remove('hidden');
  $('#progress-fill').style.width = `${p.percent || 0}%`;
  $('#progress-label').textContent = `${p.done}/${p.total} steps complete${p.failed ? ` · ${p.failed} failed` : ''}`;
}
function renderVerification(v) {
  if (!v) return;
  const box = $('#verification');
  box.classList.remove('hidden');
  box.innerHTML = `<div class="panel-head"><h3>Verification</h3>
      <span class="badge ${v.state === 'completed' ? 'capable' : 'demo'}">${esc(v.state)}</span></div>
    ${v.checks.map(c => `<div class="check ${c.ok ? 'pass' : 'fail'}"><span class="k">${c.ok ? '✓' : '✗'}</span>
      <span><b>${esc(c.name)}</b> — ${esc(c.detail)}</span></div>`).join('')}
    <p class="fineprint" style="margin-top:8px">${esc(v.summary || '')}</p>`;
}
function showPreview(url) {
  if (!url) return;
  const box = $('#preview-box');
  box.classList.remove('hidden');
  const full = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  $('#preview-frame').src = full;
  $('#preview-open').href = url;
  $('#preview-reload').onclick = () => { $('#preview-frame').src = url + '?t=' + Date.now(); };
}
function renderApproval(ev) {
  const slot = $('#approval-slot');
  const card = document.createElement('div');
  card.className = 'card';
  card.style.margin = '0 0 8px';
  card.innerHTML = `<div style="display:flex;gap:10px;justify-content:space-between;align-items:center;flex-wrap:wrap">
      <div><b>Approval required</b> — <code>${esc(ev.action)}</code>
      <div class="fineprint">${esc(ev.detail)}</div></div>
      <div class="row-inline">
        <button class="ghost small" data-deny>Deny</button>
        <button class="primary small" data-approve>Approve</button>
      </div></div>`;
  card.querySelector('[data-approve]').onclick = () => decide(ev.id, true, card);
  card.querySelector('[data-deny]').onclick = () => decide(ev.id, false, card);
  slot.appendChild(card);
}
async function decide(id, approved, card) {
  try {
    await api(`/api/approvals/${id}`, { method: 'POST', body: JSON.stringify({ approved }) });
    card.querySelector('.row-inline').innerHTML =
      `<span class="badge ${approved ? 'capable' : 'demo'}">${approved ? 'approved' : 'denied'}</span>`;
    setTimeout(() => card.remove(), 2600);
  } catch (e) { toast(e.message); }
}

/* ----------------------------------------------------------------- projects */
async function loadProjects() {
  try {
    const data = await api('/api/projects');
    const sel = $('#project-select');
    const current = state.project;
    sel.innerHTML = `<option value="">no project</option>` +
      data.projects.map(p => `<option value="${esc(p.id)}">${esc(p.title || p.name)}</option>`).join('');
    if (current && data.projects.some(p => p.id === current)) sel.value = current;
    renderProjectList(data.projects);
  } catch (_) { /* unauthenticated */ }
}
$('#project-select').addEventListener('change', (e) => { state.project = e.target.value; });
$('#new-project').addEventListener('click', async () => {
  const name = prompt('Project name');
  if (!name) return;
  try {
    const p = await api('/api/projects', { method: 'POST', body: JSON.stringify({ name }) });
    state.project = p.id;
    await loadProjects();
    $('#project-select').value = p.id;
    toast(`created ${p.id}`);
  } catch (e) { toast(e.message); }
});
function renderProjectList(projects) {
  const list = $('#project-list');
  list.innerHTML = projects.length ? '' : '<p class="muted">No projects yet — ask KAIRO to build one.</p>';
  projects.forEach(p => {
    const el = document.createElement('div');
    el.className = 'pcard' + (state.projectDetail?.project?.id === p.id ? ' active' : '');
    el.innerHTML = `<div class="name">${esc(p.title || p.name)}</div>
      <div class="sub"><span>${esc(p.kind || 'project')}</span>
      <span>${p.files || 0} files</span><span>${fmtBytes(p.bytes)}</span>
      <span class="${p.preview === 'running' ? 'badge capable' : ''}">${esc(p.preview || 'stopped')}</span></div>`;
    el.onclick = () => openProject(p.id);
    list.appendChild(el);
  });
}
$('#create-project').addEventListener('click', async () => {
  const name = $('#new-project-name').value.trim();
  if (!name) return toast('enter a project name');
  try {
    const p = await api('/api/projects', { method: 'POST', body: JSON.stringify({ name }) });
    $('#new-project-name').value = '';
    await loadProjects();
    openProject(p.id);
  } catch (e) { toast(e.message); }
});

async function openProject(id) {
  try {
    const detail = await api(`/api/projects/${id}`);
    state.projectDetail = detail;
    state.project = id;
    $('#project-select').value = id;
    renderProjectDetail(detail);
    $$('.pcard').forEach(c => c.classList.remove('active'));
    loadProjects();
  } catch (e) { toast(e.message); }
}
function renderProjectDetail(d) {
  const p = d.project, meta = d.meta || {}, prev = d.preview || {};
  const box = $('#project-detail');
  box.innerHTML = `
    <div class="card">
      <div class="view-head" style="margin-bottom:8px">
        <div><h2 style="margin:0">${esc(meta.title || p.name)}</h2>
          <div class="fineprint">${esc(meta.kind || p.kind || 'project')} · ${esc(meta.stack || '')}</div></div>
        <div class="row-inline">
          <a class="ghost small" href="/api/projects/${esc(p.id)}/export" target="_blank" rel="noopener">Export ZIP</a>
          <button class="ghost small" id="del-project">Delete</button>
        </div>
      </div>
      <div class="fineprint" style="margin-bottom:8px">run: <code>${esc(meta.run_command || 'not set')}</code>
        · ${d.tree.filter(t => t.type === 'file').length} files · ${fmtBytes(d.bytes)}
        ${d.git ? ' · git repo' : ''}</div>
      <div class="row-inline" style="margin-bottom:10px">
        <button class="primary small" id="pv-start">Start preview</button>
        <button class="ghost small" id="pv-stop">Stop</button>
        <button class="ghost small" id="pv-reload">Reload frame</button>
        <button class="ghost small" id="pv-logs">Show logs</button>
        <span class="badge ${prev.status === 'running' ? 'capable' : ''}">${esc(prev.status || 'stopped')}</span>
      </div>
      <div class="detail-grid">
        <div class="tree" id="ptree"></div>
        <div class="editor">
          <div class="row-inline"><input id="file-path" placeholder="path/to/file" style="flex:1">
            <button class="ghost small" id="open-file">Open</button>
            <button class="primary small" id="save-file">Save</button></div>
          <textarea id="file-content" spellcheck="false" placeholder="Select a file in the tree…"></textarea>
        </div>
      </div>
      <div id="pv-frame-wrap" class="preview-box ${prev.status === 'running' ? '' : 'hidden'}" style="margin-top:12px">
        <div class="panel-head"><h3>Preview</h3>
          <a id="pv-open" class="ghost small" target="_blank" rel="noopener"
             href="/api/preview/${esc(p.id)}/">Open in new tab</a></div>
        <iframe id="pv-frame" title="preview" src="${prev.status === 'running' ? `/api/preview/${esc(p.id)}/?t=${Date.now()}` : 'about:blank'}"></iframe>
      </div>
      <pre id="pv-logs-out" class="log hidden" style="margin-top:10px"></pre>
    </div>`;
  const tree = $('#ptree');
  d.tree.forEach(t => {
    const row = document.createElement('div');
    row.className = t.type === 'dir' ? 'dir' : '';
    row.textContent = (t.type === 'dir' ? '▸ ' : '· ') + t.path;
    if (t.type === 'file') row.onclick = () => { $('#file-path').value = t.path; openFile(p.id, t.path); $$('#ptree div').forEach(x => x.classList.remove('sel')); row.classList.add('sel'); };
    tree.appendChild(row);
  });
  $('#open-file').onclick = () => openFile(p.id, $('#file-path').value);
  $('#save-file').onclick = async () => {
    const path = $('#file-path').value.trim();
    if (!path) return toast('no file selected');
    try {
      await api(`/api/projects/${p.id}/file`, { method: 'PUT', body: JSON.stringify({ path, content: $('#file-content').value }) });
      toast('saved'); openProject(p.id);
    } catch (e) { toast(e.message); }
  };
  $('#pv-start').onclick = async () => {
    $('#pv-start').disabled = true;
    try {
      const res = await api(`/api/projects/${p.id}/preview/start`, { method: 'POST', body: JSON.stringify({ command: meta.run_command || '' }) });
      if (res.status === 'running') { toast(`preview live on port ${res.port}`); openProject(p.id); }
      else { toast(`failed: ${res.error || 'unknown'}`); $('#pv-logs-out').classList.remove('hidden'); $('#pv-logs-out').textContent = res.error || ''; }
    } catch (e) { toast(e.message); }
    $('#pv-start').disabled = false;
  };
  $('#pv-stop').onclick = async () => {
    try { await api(`/api/projects/${p.id}/preview/stop`, { method: 'POST' }); openProject(p.id); } catch (e) { toast(e.message); }
  };
  $('#pv-reload').onclick = () => { const f = $('#pv-frame'); if (f) f.src = `/api/preview/${p.id}/?t=${Date.now()}`; };
  $('#pv-logs').onclick = async () => {
    try {
      const r = await api(`/api/projects/${p.id}/preview/logs?lines=120`);
      const out = $('#pv-logs-out');
      out.classList.remove('hidden');
      out.textContent = r.log || '(no log output — is the preview running?)';
    } catch (e) { toast(e.message); }
  };
  $('#del-project').onclick = async () => {
    if (!confirm(`Delete project "${p.name}" and all its files?`)) return;
    try {
      await api(`/api/projects/${p.id}`, { method: 'DELETE' });
      state.projectDetail = null; state.project = '';
      $('#project-detail').innerHTML = '<p class="muted">Project deleted.</p>';
      loadProjects();
    } catch (e) { toast(e.message); }
  };
}
async function openFile(projectId, path) {
  if (!path) return;
  try {
    const r = await api(`/api/projects/${projectId}/file?path=${encodeURIComponent(path)}`);
    $('#file-content').value = r.content;
  } catch (e) { toast(e.message); }
}

/* ------------------------------------------------------------------- memory */
async function loadMemory() {
  try {
    const data = await api('/api/memory');
    const list = $('#memory-list');
    list.innerHTML = data.memories.length ? '' : '<p class="muted">No memories stored yet.</p>';
    data.memories.forEach(m => {
      const el = document.createElement('div');
      el.className = 'item';
      el.innerHTML = `<div class="body"><div class="tag">${esc(m.kind)}${m.pinned ? ' · pinned' : ''}
        · ${relTime(m.created_at)}</div><div class="txt">${esc(m.content)}</div></div>
        <div class="actions"><button class="ghost small" data-pin>${m.pinned ? 'Unpin' : 'Pin'}</button>
        <button class="ghost small" data-del>Delete</button></div>`;
      el.querySelector('[data-del]').onclick = async () => {
        await api(`/api/memory/${m.id}`, { method: 'DELETE' });
        loadMemory();
      };
      el.querySelector('[data-pin]').onclick = async () => {
        await api(`/api/memory/${m.id}`, { method: 'PATCH', body: JSON.stringify({ pinned: !m.pinned }) });
        loadMemory();
      };
      list.appendChild(el);
    });
  } catch (e) { toast(e.message); }
}
$('#memory-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    await api('/api/memory', { method: 'POST', body: JSON.stringify({ content: $('#memory-input').value, kind: $('#memory-kind').value }) });
    $('#memory-input').value = ''; loadMemory(); toast('remembered');
  } catch (ex) { toast(ex.message); }
});
$('#wipe-memory').addEventListener('click', async () => {
  if (!confirm('Delete all of your memories? This cannot be undone.')) return;
  try { const r = await api('/api/memory', { method: 'DELETE' }); toast(`deleted ${r.deleted}`); loadMemory(); }
  catch (e) { toast(e.message); }
});

/* ---------------------------------------------------------------------- lab */
async function loadLab() {
  try {
    const s = await api('/api/lab/status');
    const ck = s.checkpoint || {};
    const meta = ck.meta || {};
    const grid = $('#lab-status');
    grid.innerHTML = `
      <div class="stat"><b>${ck.exists ? 'ready' : 'none'}</b><span>checkpoint</span></div>
      <div class="stat"><b>${(meta.params_total || 0).toLocaleString()}</b><span>parameters</span></div>
      <div class="stat"><b>${meta.val_loss ?? '—'}</b><span>val loss</span></div>
      <div class="stat"><b>${meta.val_bits_per_token ?? '—'}</b><span>bits / token</span></div>
      <div class="stat"><b>${meta.steps ?? 0}</b><span>steps trained</span></div>
      <div class="stat"><b>${(s.runs || []).length}</b><span>recorded runs</span></div>`;
    const bench = $('#benchmarks');
    const rows = s.benchmarks || [];
    bench.innerHTML = rows.length ? '' : '<p class="muted">No benchmark runs yet — press “Run evaluation”.</p>';
    rows.forEach(b => {
      const when = new Date(b.created_at).toLocaleString();
      const detail = b.detail || {};
      const el = document.createElement('div');
      el.className = 'item';
      el.innerHTML = `<div class="body"><div class="tag">${esc(b.suite)} · ${esc(b.model_id)}
        · ${esc(detail.tier || '')} · ${esc(when)}</div>
        <div class="txt">score ${b.score}/100 · ${detail.passed ?? 0} pass,
        ${detail.failed ?? 0} fail, ${detail.not_applicable ?? 0} n/a</div></div>`;
      bench.appendChild(el);
    });
    if (!ck.exists) toast('No checkpoint yet — start a training run to create one.');
  } catch (e) { toast(e.message); }
}
$('#train-btn').addEventListener('click', async () => {
  const preset = $('#train-preset').value;
  const mode = $('#train-mode').value;
  const steps = parseInt($('#train-steps').value || '200', 10);
  try {
    const r = await api('/api/lab/train', { method: 'POST', body: JSON.stringify({ preset, steps, mode }) });
    toast(`training started: ${r.job_id}`);
    const log = $('#train-log');
    log.classList.remove('hidden'); log.textContent = 'starting…';
    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const j = await api(`/api/lab/jobs/${r.job_id}`);
        log.textContent = j.tail || '…';
        if (j.status === 'finished' || j.status === 'failed') {
          clearInterval(state.pollTimer);
          toast(`training ${j.status}`);
          loadLab();
        }
      } catch (_) { clearInterval(state.pollTimer); }
    }, 2500);
  } catch (e) { toast(e.message); }
});
$('#run-eval').addEventListener('click', async () => {
  const btn = $('#run-eval'); btn.disabled = true; btn.textContent = 'Evaluating…';
  try {
    const r = await api('/api/lab/eval', { method: 'POST', body: JSON.stringify({ suite: 'core', model_id: state.activeModel }) });
    toast(`score ${r.score}/100 — ${r.passed} pass, ${r.failed} fail, ${r.not_applicable} n/a`);
    loadLab();
  } catch (e) { toast(e.message); }
  btn.disabled = false; btn.textContent = 'Run evaluation';
});

/* ------------------------------------------------------------------- models */
function tierBadge(tier) {
  return `<span class="badge ${esc(tier)}">${esc(tier)}</span>`;
}

function renderModels(data) {
  const rt = data.runtime || {};
  $('#runtime-report').innerHTML = `
    <div class="row" style="gap:10px;flex-wrap:wrap;align-items:center">
      <span class="chip">inference runtime: <b>${rt.llama_cpp ? 'llama.cpp ready' : 'not installed'}</b></span>
      <span class="chip">GGUF files: <b>${rt.gguf_files_found ?? 0}</b></span>
      <span class="chip">free RAM: <b>${rt.free_ram_mb ?? '?'} MiB</b></span>
      <span class="chip">threads: <b>${rt.threads ?? '?'}</b></span>
    </div>
    ${rt.llama_cpp ? '' : `<p class="muted small">${esc(rt.llama_cpp_detail || '')} — GGUF loading is
      unavailable until the runtime is installed. Hosted endpoints work regardless.</p>`}`;

  const list = $('#model-list');
  list.innerHTML = '';
  (data.models || []).forEach(m => {
    const meta = [m.params, m.quant, m.context ? `ctx ${m.context}` : '',
                  m.architecture, m.license].filter(Boolean).join(' · ');
    const el = document.createElement('div');
    el.className = 'item';
    el.innerHTML = `
      <div class="body">
        <div class="tag">${esc(m.provider)} · ${esc(m.id)} ${m.id === data.active ? '· <b>active</b>' : ''}</div>
        <div class="txt"><b>${esc(m.label)}</b> ${tierBadge(m.tier)}
          <span class="muted small">${m.available ? 'available' : 'not loaded'}</span></div>
        <div class="muted small">${esc(meta || 'no metadata')}</div>
        <div class="muted small" id="notes-${esc(m.id)}">${esc(m.notes || '')}</div>
        <div class="row" style="gap:8px;margin-top:6px">
          <button class="ghost small" data-use="${esc(m.id)}">Use</button>
          <button class="ghost small" data-verify="${esc(m.id)}">Verify capability</button>
          <button class="ghost small" data-health="${esc(m.id)}">Health</button>
          ${m.id.startsWith('kairo-') ? '' : `<button class="ghost small danger" data-forget="${esc(m.id)}">Remove</button>`}
        </div>
      </div>`;
    list.appendChild(el);
  });

  list.querySelectorAll('[data-use]').forEach(b => b.addEventListener('click', async () => {
    try {
      await api(`/api/models/active?model_id=${encodeURIComponent(b.dataset.use)}`, { method: 'POST' });
      toast(`active model: ${b.dataset.use}`);
      loadModels(); loadSessionModels();
    } catch (e) { toast(e.message); }
  }));
  list.querySelectorAll('[data-health]').forEach(b => b.addEventListener('click', async () => {
    b.disabled = true; const label = b.textContent; b.textContent = 'checking…';
    try {
      const h = await api(`/api/models/health?model_id=${encodeURIComponent(b.dataset.health)}&force=true`);
      toast(h.ok ? `healthy: ${h.detail}` : `unhealthy: ${h.detail}`);
      const note = document.getElementById(`notes-${b.dataset.health}`);
      if (note) note.textContent = h.detail;
    } catch (e) { toast(e.message); }
    b.disabled = false; b.textContent = label;
  }));
  list.querySelectorAll('[data-verify]').forEach(b => b.addEventListener('click', () => verifyModel(b.dataset.verify, b)));
  list.querySelectorAll('[data-forget]').forEach(b => b.addEventListener('click', async () => {
    try { await api(`/api/models/${encodeURIComponent(b.dataset.forget)}`, { method: 'DELETE' });
      toast('model removed'); loadModels(); } catch (e) { toast(e.message); }
  }));
}

function renderVerifyReport(r) {
  const box = $('#verify-report');
  box.classList.remove('hidden');
  const rows = (r.probes || []).map(p => `
    <div class="item"><div class="body">
      <div class="tag">${p.passed ? 'pass' : 'FAIL'}${p.critical ? ' · critical' : ''} · ${esc(p.id)} · ${p.seconds}s</div>
      <div class="txt">${esc(p.output || p.error || '(no output)')}</div>
      <div class="muted small">${esc(p.why || '')}</div>
    </div></div>`).join('');
  box.innerHTML = `
    <h3 style="margin:16px 0 6px">Verification — ${tierBadge(r.verdict)} ${r.score}% (${r.passed}/${r.total})</h3>
    <div class="muted small">${esc(r.reason)} · ${r.throughput_tokens_per_second} tok/s ·
      fingerprint ${esc(r.fingerprint)} · ${esc(r.checked_at)}</div>
    <div class="list">${rows}</div>`;
}

async function verifyModel(modelId, btn) {
  const label = btn ? btn.textContent : '';
  if (btn) { btn.disabled = true; btn.textContent = 'measuring…'; }
  try {
    const r = await api(`/api/models/${encodeURIComponent(modelId)}/verify`, { method: 'POST' });
    renderVerifyReport(r);
    toast(`verdict: ${r.verdict} (${r.passed}/${r.total} probes, ${r.throughput_tokens_per_second} tok/s)`);
    loadModels(); loadSessionModels();
  } catch (e) { toast(e.message); }
  if (btn) { btn.disabled = false; btn.textContent = label; }
}

async function loadModels() {
  try { renderModels(await api('/api/models')); } catch (e) { toast(e.message); }
}

async function loadSessionModels() {
  try {
    const s = await api('/api/session');
    state.models = s.models;
    state.activeModel = s.active_model;
    renderModelChip();
  } catch (_) {}
}

$('#model-rescan').addEventListener('click', async () => {
  const b = $('#model-rescan'); b.disabled = true; b.textContent = 'Scanning…';
  try {
    const r = await api('/api/models/rescan', { method: 'POST' });
    toast(`found ${r.models.length} model(s)`);
    loadModels();
  } catch (e) { toast(e.message); }
  b.disabled = false; b.textContent = 'Rescan models/';
});

$('#attach-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const url = $('#attach-url').value.trim();
  const name = $('#attach-model').value.trim();
  if (!url || !name) return toast('endpoint URL and model name are required');
  const btn = e.target.querySelector('button');
  btn.disabled = true; btn.textContent = 'Attaching…';
  try {
    await api('/api/models/attach', { method: 'POST', body: JSON.stringify({
      base_url: url, model_name: name, api_key: $('#attach-key').value.trim() }) });
    toast('endpoint attached — run Verify capability to rank it');
    $('#attach-key').value = '';
    loadModels();
  } catch (ex) { toast(ex.message); }
  btn.disabled = false; btn.textContent = 'Attach endpoint';
});

/* ------------------------------------------------------------------- system */
async function loadSystem() {
  loadModels();
  try {
    const s = await api('/api/system');
    const h = s.host, r = s.runtime;
    $('#system-grid').innerHTML = `
      <div class="stat"><b>${h.cpu_count}</b><span>vCPU · load ${h.load_1m.toFixed(2)}</span></div>
      <div class="stat"><b>${h.ram_used}</b><span>of ${h.ram_total} RAM</span></div>
      <div class="stat"><b>${h.disk_free}</b><span>free of ${h.disk_total}</span></div>
      <div class="stat"><b>${h.gpu ? 'yes' : 'none'}</b><span>GPU</span></div>
      <div class="stat"><b>${esc(r.python)}</b><span>Python</span></div>
      <div class="stat"><b>${esc(r.version)}</b><span>KAIRO</span></div>`;
    const tools = await api('/api/tools');
    $('#tools-list').innerHTML = tools.tools.map(t => `
      <div class="item"><div class="body"><div class="tag">${esc(t.category)} · ${esc(t.danger)}</div>
      <div class="txt"><b>${esc(t.name)}</b> — ${esc(t.description)}</div>
      <div class="fineprint">params: ${esc(Object.keys(t.params).join(', ') || 'none')}</div></div></div>`).join('');
    try {
      const a = await api('/api/audit?lines=40');
      $('#audit-log').textContent = a.events.slice(-25).map(e =>
        `${e.ts}  ${e.event}  ${e.actor || ''}  ${JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k]) => !['ts', 'event', 'actor'].includes(k)))).slice(0, 170)}`).join('\n') || '(empty)';
    } catch (_) { $('#audit-log').textContent = 'owner role required to read the audit log'; }
    const models = s.models || [];
    const capable = models.filter(m => m.tier === 'capable' && m.available);
    if (capable.length) {
      $('#attach-card').innerHTML = `<h2>Attached capable model</h2>
        <p class="muted">${esc(capable[0].label)} is loaded and verified available. Switch models
        from the header chip; capabilities are only advertised once benchmarks pass.</p>`;
    }
  } catch (e) { toast(e.message); }
}
$('#refresh-system').addEventListener('click', loadSystem);

/* ------------------------------------------------------------------- start */
(async function init() {
  try {
    const h = await fetch('/api/health').then(r => r.json());
    document.title = `${h.product} — Autonomous Intelligence System`;
  } catch (_) {}
  await boot();
})();
