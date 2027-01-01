// bonsai, the app. This file draws the window from what a back end gives it, and there are two that
// give it the same shapes. Opened as a file, the page is a design prototype: sample data (data.js) and
// a pretend back end (sim.js). Served by bonsai, it is the app: live.js stands in their place, and
// behind it bonsai itself (bonsai/web.py). `LIVE` says which of the two it is. Text from the model,
// from the box and from the keyboard only ever enters the page as text nodes, as in bonsai/page.html.
//
// Laid out in the order of the window: sidebar, the middle (chat, then ask and code), the inspector,
// sheets and dialogs, the screens before the app, and last the review bar, which only the prototype has.

(() => {
  'use strict';
  const cfg = DATA.config;
  const LIVE = !!Sim.LIVE;                 // bonsai itself is behind the window, not the samples
  const OWN = LIVE && !!Sim.OWN;           // ... and the page is in the app's own window (app/bonsai.swift), not in a browser's tab
  const NS = 'http://www.w3.org/2000/svg';
  const query = new URLSearchParams(location.search);
  const PRISTINE = LIVE ? null : structuredClone({ conversations: DATA.conversations, asks: DATA.asks, codeRuns: DATA.codeRuns, store: cfg.store, projects: DATA.projects });

  // ------------------------------------------------------------------ small helpers

  const $ = (sel, root = document) => root.querySelector(sel);
  const PROPS = new Set(['value', 'checked', 'disabled', 'hidden', 'open', 'tabIndex', 'placeholder', 'rows', 'type', 'title', 'id', 'spellcheck', 'htmlFor']);

  // h('button.btn.primary', { onclick }, icon('check'), 'Done')
  function h(spec, props, ...kids) {
    const parts = spec.split('.');
    const el = document.createElement(parts[0] || 'div');
    if (parts.length > 1) el.className = parts.slice(1).join(' ');
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className += (el.className ? ' ' : '') + v;
      else if (k === 'style') for (const [p, val] of Object.entries(v)) el.style.setProperty(p, val);
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else if (PROPS.has(k)) el[k] = v;
      else el.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
    return el;
  }
  function svg(tag, attrs, ...kids) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) el.setAttribute(k, v);
    el.append(...kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false));
    return el;
  }
  const icon = (name, cls) => svg('svg', { class: 'ic' + (cls ? ' ' + cls : ''), 'aria-hidden': 'true' }, svg('use', { href: '#i-' + name }));
  // the name, pixel for pixel as on the landing page
  const WORDMARK = 'M0 0h1v1h-1zM0 1h1v1h-1zM0 2h1v1h-1zM2 2h2v1h-2zM0 3h2v1h-2zM4 3h1v1h-1zM0 4h1v1h-1zM4 4h1v1h-1zM0 5h1v1h-1zM4 5h1v1h-1zM0 6h4v1h-4zM7 2h3v1h-3zM6 3h1v1h-1zM10 3h1v1h-1zM6 4h1v1h-1zM10 4h1v1h-1zM6 5h1v1h-1zM10 5h1v1h-1zM7 6h3v1h-3zM12 2h4v1h-4zM12 3h1v1h-1zM16 3h1v1h-1zM12 4h1v1h-1zM16 4h1v1h-1zM12 5h1v1h-1zM16 5h1v1h-1zM12 6h1v1h-1zM16 6h1v1h-1zM19 2h4v1h-4zM18 3h1v1h-1zM19 4h3v1h-3zM22 5h1v1h-1zM18 6h4v1h-4zM25 2h3v1h-3zM28 3h1v1h-1zM25 4h4v1h-4zM24 5h1v1h-1zM28 5h1v1h-1zM25 6h4v1h-4zM30 0h1v1h-1zM30 2h1v1h-1zM30 3h1v1h-1zM30 4h1v1h-1zM30 5h1v1h-1zM30 6h1v1h-1z';
  const wordmark = () => svg('svg', { class: 'wordmark', viewBox: '0 0 31 7', role: 'img', 'aria-label': 'bonsai', 'shape-rendering': 'crispEdges' }, svg('path', { d: WORDMARK }));
  // The window's three lights. The prototype draws them. In the app's own window they are the window's, and
  // this is the room the page keeps free for them: as wide as the window says its lights reach (`lightsEnd`,
  // from the window's left edge; they begin 20px in, as these do).
  let lightsEnd = 0;
  const lights = () => { const room = h('span.lights', { 'aria-hidden': 'true' }, h('i'), h('i'), h('i')); if (lightsEnd) room.style.width = `${lightsEnd - 20}px`; return room; };

  const fmt = (n) => Math.round(Number(n)).toLocaleString('en-US');
  const timeOf = (iso) => iso.slice(11, 16);
  const span = (seconds) => {
    const s = Math.round(seconds);
    if (s < 90) return `${s} s`;
    return `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}`;
  };
  const mmss = (seconds) => { const s = Math.max(0, Math.round(seconds)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
  const plural = (n, word) => `${fmt(n)} ${word}${n === 1 ? '' : 's'}`;
  const has = (v) => v !== null && v !== undefined;
  // The day of a message as a title says it: Today, the weekday for the six days before, else the date.
  const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const dayOf = (iso) => {
    const d = new Date(iso.slice(0, 10) + 'T12:00:00'), now = Sim.now();
    const ago = Math.round((Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()) - Date.UTC(d.getFullYear(), d.getMonth(), d.getDate())) / 864e5);
    if (ago === 0) return 'Today';
    if (ago > 0 && ago < 7) return WEEKDAYS[d.getDay()];
    return `${d.getDate()} ${MONTHS[d.getMonth()]}${d.getFullYear() === now.getFullYear() ? '' : ' ' + d.getFullYear()}`;
  };
  // what a file or folder is, in the words of bonsai/ask.py::gather
  const described = (s) => [s.kind !== 'file' && has(s.files) ? plural(s.files, 'file') : null, has(s.chars) ? `${fmt(s.chars)} characters` : null].filter(Boolean).join(', ')
    + (s.kind === 'folder' && s.leftOut ? `; left out ${plural(s.leftOut, 'hidden, binary, linked or large file')}` : '');
  const sourceName = (s) => s.name + (s.kind === 'folder' ? '/' : '');
  // a file, a folder, or one of the assistant's places (General or a project)
  const sourceIcon = (s) => (s.kind === 'folder' ? 'folder' : s.kind === 'place' ? 'ask' : 'doc');
  const copyText = (text) => { try { navigator.clipboard.writeText(text); } catch (e) { /* no clipboard here */ } };
  const tickers = new Set();
  const ticker = (width = 5) => { const n = h('span.ticker'); tickers.add(Bits.ticker(n, width)); return n; };

  // ------------------------------------------------------------------ what the window is showing

  const S = {
    mode: 'chat', sidebar: true, inspector: true,
    theme: query.get('theme') || (LIVE ? cfg.look.theme : 'system'), size: query.get('size') || 'default',
    frame: !LIVE && query.get('frame') !== 'off', bar: !LIVE && query.get('bar') !== 'off', screen: 'chat',
    chat: { state: Sim.state(), generating: false, think: false, long: false, query: '', notice: null, handle: null, live: null, prefill: '', held: false, archive: false, renaming: null },
    ask: { id: null, draft: null, live: null, nobox: false, filter: '', scope: 'general', naming: false },
    code: { id: null, draft: null, live: null, refused: false, filter: '' },
    layer: null, boot: null, switching: false, dropping: false, stopped: false,
    uses: LIVE ? { ...DATA.uses } : { chat: true, ask: true, code: true }, docker: true,
  };
  let V = {};          // the nodes of the view in the middle that are updated in place
  let I = {};          // the same for the inspector
  let tree = null;     // the bit tree that is growing somewhere, so it can be stopped

  // The three uses. Each can be left out (the page after the first start, or Settings); one at least stays.
  // `use` and `what` are how a use is offered there; `docker` says it runs code the model writes, in the box.
  const MODES = [
    { id: 'chat', name: 'Chat', icon: 'chat', hint: 'Classic chat: the model answers from what is in its window', fresh: 'New conversation', find: 'Search every message',
      use: 'Chat', what: 'Classic chat with the model: questions, drafts, explanations.', docker: false },
    { id: 'ask', name: 'Assistant', icon: 'ask', hint: 'A personal assistant: answers from your own files and notes', fresh: 'New question', find: 'Filter questions',
      use: 'Personal assistant', what: 'Answers from your own files and notes. It only reads: it never changes, sends or deletes anything.', docker: true },
    { id: 'code', name: 'Code', icon: 'code', hint: 'A coding agent: a change to a project, shown as a diff first', fresh: 'New task', find: 'Filter tasks',
      use: 'Coding agent', what: 'Makes a change to a project on a copy, runs the tests there, and shows you the diff before anything is written.', docker: true },
  ];
  const inUse = () => MODES.filter((m) => S.uses[m.id]);
  // What a use that runs the model's code needs, and whether this Mac has it.
  const hasDocker = () => (LIVE ? DATA.box.installed !== false : S.docker);
  const getDocker = () => h('a', { href: 'https://www.docker.com/products/docker-desktop/', target: '_blank', rel: 'noopener noreferrer' }, 'Get Docker');
  const dockerNeed = () => (hasDocker()
    ? h('span.req.ok', null, icon('shield'), LIVE && DATA.box.known === false ? 'Needs Docker, for the box the model’s code runs in.' : 'Needs Docker, for the box the model’s code runs in. It is on this Mac.')
    : h('span.req.missing', null, icon('alert'), 'Needs Docker, for the box the model’s code runs in. It is not on this Mac yet.', LIVE ? getDocker() : h('button', { type: 'button' }, 'Get Docker')));
  // When the box's test last ran, in words.
  const ago = (iso) => {
    const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    return s < 90 ? 'just now' : s < 3600 ? `${Math.round(s / 60)} minutes ago` : s < 86400 * 1.5 ? (s < 5400 ? 'an hour ago' : `${Math.round(s / 3600)} hours ago`) : `${Math.round(s / 86400)} days ago`;
  };
  const boxChecked = () => (DATA.box.checked_at ? ago(DATA.box.checked_at) : DATA.box.checked);
  const runsOf = (mode) => (mode === 'ask' ? DATA.asks : DATA.codeRuns);

  // The assistant's places. General is its main one: it has files and folders of its own attached, and it also
  // reads the projects that are switched on for it. A project is for one thing, and a question asked in it reads
  // that project's attachments and nothing else. A place is named 'general' or by its project's number.
  const projectOf = (id) => DATA.projects.list.find((p) => p.id === id);
  const placeName = (scope) => (scope === 'general' ? 'General' : (projectOf(scope) || { name: 'A project' }).name);
  // Where a run is listed: in its place. One about a single file or folder, or of a project that is gone, is General's.
  const placeOf = (run) => (run.scope && run.scope.id !== 'general' && projectOf(run.scope.id) ? run.scope.id : 'general');
  const ownSources = (scope) => (scope === 'general' ? DATA.projects.general.sources : (projectOf(scope) || { sources: [] }).sources);
  // What a question asked in a place reads, as one thing to show: null if nothing there can be read.
  function placeSource(scope) {
    const reads = [...ownSources(scope), ...(scope === 'general' ? DATA.projects.list.filter((p) => p.inGeneral).flatMap((p) => p.sources) : [])].filter((x) => !x.missing);
    if (!reads.length) return null;
    const sum = (key) => reads.reduce((n, x) => n + (x[key] || 0), 0);
    return { kind: 'place', name: placeName(scope), path: '', files: sum('files'), chars: sum('chars'), leftOut: sum('leftOut'), attached: reads.length };
  }
  function setPlace(scope) {
    const s = S.ask;
    if (s.scope === scope && !s.id) return;
    Object.assign(s, { scope, naming: false, id: s.live && s.live.running && placeOf(s.live.run) === scope ? s.live.run.id : null, draft: null });
    if (!(s.live && s.live.running)) s.live = null;
    render();
  }
  // What bonsai answered after a place was changed: the form is drawn again with it, or says why not.
  const placed = (d) => (error) => { d.error = error || null; if (!error) d.path = ''; if (S.mode === 'ask' && S.ask.draft === d) { renderSidebar(); mountForm('ask'); } };

  // The run of Ask or Code that is going on, if one is. There is one model, so there is at most one.
  function liveRun() {
    for (const mode of ['ask', 'code']) { const l = S[mode].live; if (l && l.running) return Object.assign(l, { mode }); }
    return null;
  }

  // The chat can be switched to a second model file, if the config names one that is there: the same model
  // with its refusals taken out ("abliterated"). `other()` is what the back end says of it; the prototype has none.
  const other = () => S.chat.state.abliterated || { available: false, on: false };
  const loadedModel = () => (other().on ? { name: other().name, detail: other().detail } : cfg.model);
  const OTHER_HINT = 'The same model with its refusals taken out. It has not been measured here, and the adapter was not trained for it, so the adapter goes off with it. A question or a change starts with the model this switch says, and its form can choose the other. Switching reloads the model, and each reply and each run is marked with the model it was written by.';
  function otherSwitch(then) {
    return h('label.switch', null, h('input', { type: 'checkbox', checked: other().on, disabled: S.chat.generating || S.switching || !!liveRun(), 'aria-label': 'Abliterated model',
      onchange: (e) => { if (then) then(); switchModel(e.target.checked); } }), h('span.track'));
  }
  function switchModel(on) {
    S.switching = true;
    S.chat.notice = { text: on ? 'Reloading with the abliterated model.' : 'Reloading with the default model.', kind: 'info', icon: 'refresh' };
    if (V.dock) paintDock();
    paintStatus();
    Sim.setAbliterated(on, (state, error) => {
      S.switching = false;
      S.chat.state = state;
      S.chat.notice = error ? { text: error, kind: 'crit' } : null;
      if (V.dock) paintDock();
      renderSidebar();
      renderInspector();
    });
  }

  // The model's state in one line: a sign, a word, and what stands under it.
  function status() {
    const live = Sim.live();
    const model = loadedModel().name + (Sim.adapterOn ? ' + trained adapter' : '');
    const run = liveRun();
    if (live.gone) return { kind: 'down', label: 'bonsai has stopped', sub: 'Start it again: bin/bonsai' };
    if (S.boot === 'loading' || live.loading) return { kind: 'busy', label: 'Loading the model', sub: model };
    // a run has a model server of its own, and the chat's is unloaded meanwhile: the run is what there is to say
    if (run) return { kind: 'busy', label: 'Working in the box', sub: run.turn ? `${run.mode === 'ask' ? 'A question' : 'A change'}, turn ${run.turn} of ${run.of}` : run.phase || 'Starting' };
    if (live.problem) return { kind: 'down', label: 'The model is not loaded', sub: live.problem.split('\n')[0].slice(0, 60) };
    if (S.switching) return { kind: 'busy', label: 'Reloading the model', sub: 'A few seconds' };
    if (live.unloaded) return { kind: 'asleep', label: 'Unloaded', sub: 'Reloads with your next message' };
    if (!live.model_reachable) return { kind: 'down', label: 'Model not answering', sub: 'Restarts with your next message' };
    if (S.chat.held) return { kind: 'held', label: 'Cooling down', sub: `Held above ${cfg.cooling.max_temp} °C` };
    if (S.chat.generating) {
      const a = S.chat.asked || {};
      const thinking = a.think && S.chat.live && !S.chat.live.answer;
      return { kind: 'busy', label: thinking ? 'Thinking' : a.long ? 'Writing in bursts' : 'Writing', sub: a.long ? '1 s of work, 2 s of rest' : model };
    }
    if (live.model_sleeping) return { kind: 'asleep', label: 'Unloaded while idle', sub: 'Reloads with your next message' };
    return { kind: 'ready', label: 'Ready', sub: model };
  }

  // ------------------------------------------------------------------ sidebar

  function renderSidebar() {
    const side = $('#sidebar');
    side.dataset.open = String(S.sidebar);
    const mode = MODES.find((m) => m.id === S.mode);
    const search = h('input', { type: 'search', placeholder: mode.find, value: S.mode === 'chat' ? S.chat.query : S[S.mode].filter, 'aria-label': mode.find, spellcheck: false,
      oninput: (e) => { if (S.mode === 'chat') S.chat.query = e.target.value; else S[S.mode].filter = e.target.value; paintSideList(); } });
    V.search = search;
    const list = h('div.side-list.scroll');
    V.sideList = list;
    // under the list: the way to the model's popover (unload it, shut bonsai down), to the box and to the settings
    V.foot = h('div.side-foot', null,
      h('button.iconbtn.model-btn', { type: 'button', title: 'The model: unload it, or shut bonsai down', 'aria-label': 'The model', 'aria-haspopup': 'dialog', onclick: (e) => toggleLayer({ kind: 'model', anchor: e.currentTarget }) }, icon('power')),
      S.mode === 'chat' ? (V.archive = h('button.foot-archive', { type: 'button', title: 'Conversations you put away. They stay stored, and a search still finds them.',
        onclick: () => { S.chat.archive = !S.chat.archive; paintSideList(); } })) : null,
      h('span.grow'),
      h('button.iconbtn', { type: 'button', title: 'The box: where the model\'s code runs', 'aria-label': 'The box', onclick: () => openLayer({ kind: 'box' }) }, icon('shield')),
      h('button.iconbtn', { type: 'button', title: 'Settings', 'aria-label': 'Settings', onclick: () => openLayer({ kind: 'settings', tab: 'model' }) }, icon('sliders')));
    // (replaceChildren would write a missing part out as the word "null": the parts that are there are picked first)
    side.replaceChildren(...[
      h('div.titlebar', null, lights(), wordmark()),
      inUse().length > 1 ? h('div.modes', { role: 'group', 'aria-label': 'What to do' }, inUse().map((m) =>
        h('button', { type: 'button', 'aria-pressed': String(S.mode === m.id), title: m.hint, onclick: () => setMode(m.id) }, icon(m.icon), m.name,
          S[m.id].live && S[m.id].live.running ? h('i.running', { title: 'A run is going on' }) : null))) : h('div.modes-none'),
      h('div.side-actions', null,
        h('button.side-new', { type: 'button', onclick: freshOne }, icon('plus'), mode.fresh, LIVE && !OWN ? null : h('kbd', null, '⌘N')),
        h('label.side-search', null, icon('search'), search, S.mode === 'chat' ? h('kbd', null, '⌘K') : null)),
      S.mode === 'ask' ? places() : null,
      list, V.foot].filter(Boolean));
    paintSideList();
  }

  // The assistant's places, above its questions: General, the projects, and a way to make one.
  function places() {
    const s = S.ask;
    const one = (scope, name, more) => h('button.place', { type: 'button', 'aria-pressed': String(s.scope === scope), onclick: () => setPlace(scope) },
      icon(scope === 'general' ? 'ask' : 'folder'), h('span.ell', null, name), more);
    const naming = h('input.place-name', { type: 'text', placeholder: 'Name of the project', maxLength: 60, spellcheck: false, 'aria-label': 'Name of the new project',
      onkeydown: (e) => {
        if (e.key === 'Escape') { s.naming = false; s.namingError = null; renderSidebar(); return; }
        if (e.key !== 'Enter' || !e.target.value.trim()) return;
        e.preventDefault();
        Sim.project({ do: 'create', name: e.target.value }, (error, got) => {
          s.namingError = error || null;
          if (!error) { s.naming = false; setPlace(got.made); return; }
          renderSidebar();
        });
      } });
    if (s.naming) setTimeout(() => naming.isConnected && naming.focus(), 0);
    return h('div.places', { role: 'group', 'aria-label': 'Where to ask' },
      h('div.side-label', null, 'Ask in'),
      one('general', 'General'),
      DATA.projects.list.map((p) => one(p.id, p.name, p.inGeneral ? h('i.in-general', { title: 'Read in General too' }) : null)),
      s.naming ? [naming, s.namingError ? h('div.place-error', { role: 'alert' }, s.namingError) : null]
        : h('button.place.new', { type: 'button', onclick: () => { s.naming = true; s.namingError = null; renderSidebar(); } }, icon('plus'), 'New project'));
  }

  function paintSideList() {
    const list = V.sideList;
    if (!list) return;
    closeMenu();
    if (V.rename) V.rename.over = true;       // a name being typed is carried over to the list as it is painted now
    list.replaceChildren();
    if (S.mode === 'chat') {
      paintArchiveButton();
      const q = S.chat.query.trim();
      if (q) { paintSearch(list, q); return; }
      // the list of conversations by the day of their last message, or the archive, which is one list
      const archive = S.chat.archive, rows = archive ? DATA.archive : DATA.conversations;
      if (archive) {
        list.append(h('button.side-item.back', { type: 'button', onclick: () => { S.chat.archive = false; paintSideList(); } }, icon('chev'), h('span.t', null, 'Conversations')),
          h('div.side-label', null, 'Archive'));
      }
      let day = '';
      for (const c of rows) {
        if (!archive && c.day !== day) { day = c.day; list.append(h('div.side-label', null, day)); }
        if (c.id === S.chat.renaming) { list.append(renameField(c)); continue; }
        list.append(h('button.side-item', { type: 'button', 'aria-current': String(c.id === S.chat.state.conversation_id), onclick: () => openConversation(c.id),
          oncontextmenu: (e) => conversationMenu(e, c) },
          h('span.t', null, c.title || 'New conversation'), h('span.when', null, c.when)));
      }
      // the store holds more than is listed: the next ones are asked for
      const older = archive ? DATA.archiveOlder : DATA.older;
      if (older > 0) list.append(h('button.side-more', { type: 'button', onclick: () => Sim.older(archive, paintSideList) }, `Show older · ${fmt(older)} more`));
      if (!rows.length) list.append(h('div.side-more', null, archive ? 'Nothing is in the archive.' : 'No conversation is stored yet.'));
      return;
    }
    const filter = S[S.mode].filter.trim().toLowerCase();
    let day = '';
    for (const run of runsOf(S.mode)) {
      if (S.mode === 'ask' && placeOf(run) !== S.ask.scope) continue;
      if (filter && !(run.question + ' ' + run.source.name).toLowerCase().includes(filter)) continue;
      if (run.day !== day) { day = run.day; list.append(h('div.side-label', null, day)); }
      const live = S[S.mode].live && S[S.mode].live.run === run && S[S.mode].live.running;
      const said = live ? [ticker(3), 'running'] : runState(run, S.mode);
      list.append(h('button.side-item.two', { type: 'button', 'aria-current': String(S[S.mode].id === run.id), onclick: () => openRun(S.mode, run.id) },
        h('span.top', null, icon(sourceIcon(run.source)), h('span.ell', null, sourceName(run.source)), h('span.state', null, said)),
        h('span.q', null, run.question)));
    }
    if (!list.children.length) list.append(h('div.side-more', null, filter ? 'Nothing matches.' : S.mode === 'ask' ? (S.ask.scope === 'general' ? 'No question has been asked yet.' : 'No question has been asked in this project yet.') : 'No task has been given yet.'));
  }
  // A conversation is given a name in its place in the list: Enter or a click elsewhere keeps it, Escape does not.
  // Without a name it goes by its first message, and an empty name gives that back.
  function renameField(c) {
    const it = V.rename = { over: false };
    const end = (keep) => {
      if (it.over) return;
      it.over = true;
      const name = input.value.replace(/\s+/g, ' ').trim();
      S.chat.renaming = null;
      if (!keep || name === (c.title || '')) { paintSideList(); return; }
      Sim.rename(c.id, name, (error, title) => {
        if (error) S.chat.notice = { text: error, kind: 'crit' };
        else {
          if (title) c.title = title;
          if (c.id === S.chat.state.conversation_id) S.chat.state.title = title;
        }
        paintSideList();
        if (V.toolbar && S.mode === 'chat') paintChatBar();
        if (error && V.notice) paintNotice();
      });
    };
    const input = h('input.side-rename', { type: 'text', value: S.chat.renameText, maxLength: 200, spellcheck: false, placeholder: 'Its first message', 'aria-label': 'The conversation’s name',
      oninput: (e) => { S.chat.renameText = e.target.value; }, onblur: () => end(true),
      onkeydown: (e) => {
        if (e.key === 'Escape') { e.stopPropagation(); end(false); } else if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); end(true); }
      } });
    setTimeout(() => { if (input.isConnected && !it.over && document.activeElement !== input) { input.focus(); input.select(); } }, 0);
    return input;
  }
  // The way into the archive, under the list. It is offered once something is in the archive, and while it is shown.
  function paintArchiveButton() {
    const b = V.archive;
    if (!b) return;
    const count = DATA.archive.length + (DATA.archiveOlder || 0);
    b.hidden = !count && !S.chat.archive;
    b.setAttribute('aria-pressed', String(S.chat.archive));
    b.replaceChildren(icon('archive'), 'Archive', h('span.count', null, fmt(count)));
  }
  const findConversation = (id) => DATA.conversations.find((c) => c.id === id) || DATA.archive.find((c) => c.id === id);
  // A conversation was put in the archive, taken out of it or deleted. If it was the open one and is gone from
  // the list, a new, empty one follows it; if not, the middle of the window stays as it is, with what is typed there.
  const afterMoved = (open) => (state, error) => {
    S.chat.state = state;
    if (S.layer && S.layer.kind === 'delete') S.layer = null;
    if (error) S.chat.notice = { text: error, kind: 'crit' };
    else if (open) { S.chat.notice = null; render(); if (V.input) V.input.focus(); return; }
    renderLayer();
    paintSideList();
    renderInspector();
    if (V.toolbar && S.mode === 'chat') paintChatBar();
    if (error && V.notice) paintNotice();
  };
  function setArchived(c, on) {
    Sim.archive(c.id, on, afterMoved(on && c.id === S.chat.state.conversation_id));
  }
  function runState(run, mode) {
    const r = run.result;
    if (mode === 'code') {
      if (r.applied) return [icon('check'), 'written'];
      if (!r.diff) return ['nothing changed'];
      return [h('span.dot.ready'), 'to review'];
    }
    if (r.answer === null) return ['no answer'];
    return r.at_limit ? ['best guess'] : [icon('check'), 'answered'];
  }

  // Every stored message is searched, in every conversation (the store keeps a full-text index).
  // The answer may come after the next letter was typed, and then it is the answer to an old question.
  let searches = 0;
  function paintSearch(list, q) {
    const asked = ++searches;
    Sim.search(q, (found) => {
      if (asked !== searches || V.sideList !== list || S.chat.query.trim() !== q) return;
      list.replaceChildren(h('div.side-label', null, found.messages ? `${plural(found.messages, 'message')} in ${plural(found.conversations, 'conversation')}` : 'No message has those words'));
      for (const hit of found.hits) {
        list.append(h('button.side-item.two', { type: 'button', onclick: () => openConversation(hit.conversation, hit.message) },
          h('span.top', null, hit.role === 'user' ? 'You' : 'bonsai', h('span.state', null, `${hit.when}${hit.archived ? ' · archived' : hit.in_window ? '' : ' · stored'}`)),
          h('span.snip', null, hit.parts.map((part) => (part.found ? h('mark', null, part.text) : part.text)))));
      }
    });
  }

  // A press of the right button on a conversation in the list opens a small menu where the pointer is,
  // inside the window: from it that one conversation is given a name, moved to the archive (or back from
  // it), which is done at once because it can be undone, or deleted, which is asked about once more first.
  let shutMenu = null;
  function closeMenu() { if (shutMenu) shutMenu(); }
  function conversationMenu(e, c) {
    e.preventDefault();
    closeMenu();
    const win = $('#window'), item = e.currentTarget, list = item.parentNode;
    const busy = S.chat.generating || S.switching;
    const why = busy ? 'A reply is being written. Stop it first.' : null;
    const menu = h('div.menu', { role: 'menu', 'aria-label': c.title || 'New conversation' },
      h('button', { type: 'button', role: 'menuitem',
        onclick: () => { closeMenu(); S.chat.renaming = c.id; S.chat.renameText = c.title || ''; paintSideList(); } }, icon('pencil'), 'Rename'),
      h('button', { type: 'button', role: 'menuitem', disabled: busy, title: why,
        onclick: () => { closeMenu(); setArchived(c, !c.archived); } }, icon(c.archived ? 'up' : 'archive'), c.archived ? 'Move back to the list' : 'Move to archive'),
      h('button.danger', { type: 'button', role: 'menuitem', disabled: busy, title: why,
        onclick: () => { closeMenu(); openLayer({ kind: 'delete', id: c.id }); } }, icon('trash'), 'Delete…'));
    win.append(menu);
    const box = win.getBoundingClientRect();
    menu.style.left = `${Math.max(6, Math.min(e.clientX - box.left, box.width - menu.offsetWidth - 6))}px`;
    menu.style.top = `${Math.max(6, Math.min(e.clientY - box.top, box.height - menu.offsetHeight - 6))}px`;
    item.classList.add('picked');
    const away = (ev) => { if (!menu.contains(ev.target)) closeMenu(); };
    shutMenu = () => {
      shutMenu = null;
      if (menu.contains(document.activeElement) && item.isConnected) item.focus();
      menu.remove();
      item.classList.remove('picked');
      document.removeEventListener('pointerdown', away, true);
      list.removeEventListener('scroll', closeMenu);
      window.removeEventListener('blur', closeMenu);
      window.removeEventListener('resize', closeMenu);
    };
    document.addEventListener('pointerdown', away, true);
    list.addEventListener('scroll', closeMenu);
    window.addEventListener('blur', closeMenu);
    window.addEventListener('resize', closeMenu);
    menu.firstChild.focus();
  }

  // The model's state in words, in the details on the right under the model's name (the sidebar used to say it
  // too, with this Mac's readings, which the details hold as well). Painted in place, and only when it changed.
  function paintStatus() {
    const node = I.status;
    if (!node) return;
    const st = status();
    const sub = st.sub && !st.sub.startsWith(loadedModel().name) ? st.sub : '';       // the model's name stands right above
    const said = `${st.kind}|${st.label}|${sub}`;
    if (node.dataset.said === said) return;
    node.dataset.said = said;
    const lead = st.kind === 'busy' ? ticker(3) : st.kind === 'held' ? icon('thermo') : h('span.dot.' + st.kind);
    node.replaceChildren(h('span.lead', { style: st.kind === 'held' ? { color: 'var(--warn-ink)' } : {} }, lead),
      h('span.what', null, st.label), ...(sub ? [h('span.sub.ell', null, sub)] : []));
  }

  function setMode(mode) {
    if (S.mode === mode || !S.uses[mode]) return;
    S.mode = mode;
    if (LIVE && mode !== 'chat') Sim.refreshBox();
    render();
  }
  function freshOne() {
    if (S.mode === 'chat') {
      if (S.chat.generating) return;
      Sim.fresh((state, error) => {
        S.chat.state = state;
        S.chat.query = '';
        S.chat.notice = error ? { text: error, kind: 'crit' } : null;
        render();
        V.input && V.input.focus();
      });
    } else {
      S[S.mode].id = null;
      S[S.mode].draft = null;
      S[S.mode].live = null;
      render();
    }
  }
  function openConversation(id, messageId) {
    if (S.chat.generating) return;
    Sim.open(id, (state, error) => {
      S.chat.state = state;
      S.chat.notice = error ? { text: error, kind: 'crit' } : null;
      S.mode = 'chat';
      render();
      if (messageId) {
        const node = V.transcript.querySelector(`[data-id="${messageId}"]`);
        if (node) { node.scrollIntoView({ block: 'center' }); node.classList.add('linked'); setTimeout(() => node.classList.remove('linked'), 2400); }
      }
    });
  }
  function openRun(mode, id) {
    const s = S[mode];
    s.refused = false;
    S.mode = mode;
    if (s.live && s.live.running) { s.id = s.live.run.id; render(); return; }
    Sim.run(mode, id, (run, error) => {
      if (!run) { s.id = null; s.live = null; s.draft = { ...(s.draft || blankDraft(mode)), error }; render(); return; }
      if (mode === 'ask') s.scope = placeOf(run);
      s.id = id;
      s.live = null;
      render();
    });
  }
  // A run starts with the model the chat is switched to: the abliterated one if that switch is on, and then without the adapter.
  const blankDraft = (mode) => ({ source: null, question: '', abliterated: other().on, adapter: !other().on && mode === 'ask' && (LIVE ? !!cfg.ask.adapter && S.chat.state.adapter.available : true), pace: 'cool', test: '', path: '', error: null });

  // ------------------------------------------------------------------ markdown and code, as text nodes only

  const KW = {
    python: 'def|class|return|if|elif|else|for|while|in|not|and|or|import|from|as|with|try|except|finally|raise|yield|lambda|pass|break|continue|is|None|True|False|global|nonlocal|assert|del|async|await',
    js: 'const|let|var|function|return|if|else|for|while|of|in|new|class|extends|import|from|export|default|null|undefined|true|false|this|typeof|async|await|break|continue|switch|case',
    docker: 'FROM|COPY|RUN|CMD|ENV|WORKDIR|ADD|EXPOSE|ENTRYPOINT|ARG|USER',
  };
  const STR = String.raw`(?:\b[rfbRFB]{1,2})?"""[\s\S]*?"""|(?:\b[rfbRFB]{1,2})?'''[\s\S]*?'''|(?:\b[rfbRFB]{1,2})?"(?:\\.|[^"\\\n])*"|(?:\b[rfbRFB]{1,2})?'(?:\\.|[^'\\\n])*'`;
  const NUM = String.raw`\b\d[\d_]*(?:\.\d+)?\b`;
  const CALL = String.raw`\b[A-Za-z_$][\w$]*(?=\()`;
  const LANG = {
    python: new RegExp(`(#.*$)|(${STR})|(${NUM})|\\b(${KW.python})\\b|(${CALL})`, 'gm'),
    js: new RegExp(`(\\/\\/.*$|\\/\\*[\\s\\S]*?\\*\\/|<!--[\\s\\S]*?-->)|(${STR}|\`(?:\\\\.|[^\`\\\\])*\`)|(${NUM})|\\b(${KW.js})\\b|(${CALL})`, 'gm'),
    html: new RegExp(`(\\/\\/.*$|\\/\\*[\\s\\S]*?\\*\\/|<!--[\\s\\S]*?-->)|(${STR})|(${NUM})|(<\\/?[A-Za-z][\\w-]*|\\/?>|\\b(?:${KW.js})\\b)|(${CALL})`, 'gm'),
    docker: new RegExp(`(#.*$)|(${STR})|(${NUM})|^(${KW.docker})\\b|(\\b\\B)`, 'gm'),
    shell: new RegExp(`(#.*$)|(${STR})|(${NUM})|(\\b\\B)|(^\\s*[\\w./-]+)`, 'gm'),
  };
  const ALIAS = { repl: 'python', py: 'python', javascript: 'js', dockerfile: 'docker', bash: 'shell', sh: 'shell' };
  const CLS = ['cm', 'st', 'nm', 'kw', 'fn'];
  function highlight(code, lang) {
    const re = LANG[ALIAS[lang] || lang];
    const out = document.createDocumentFragment();
    if (!re) { out.append(code); return out; }
    re.lastIndex = 0;
    let last = 0, m;
    while ((m = re.exec(code))) {
      if (!m[0]) { re.lastIndex++; continue; }
      if (m.index > last) out.append(code.slice(last, m.index));
      const which = m.slice(1).findIndex((g) => g !== undefined);
      out.append(h('span.' + CLS[which], null, m[0]));
      last = m.index + m[0].length;
    }
    if (last < code.length) out.append(code.slice(last));
    return out;
  }

  const FOLD_OVER = 26;       // a block of more lines than this starts folded
  function codeCard(code, lang, opts = {}) {
    const lines = code.split('\n').length;
    const card = h('div.code');
    const copied = h('span', null, 'Copy');
    const label = opts.label || (lang === 'repl' ? 'python · runs in the box' : lang || 'text');
    card.append(h('div.code-bar', null, h('span.lang', null, label),
      opts.bare ? null : h('button', { type: 'button', title: 'Copy this code', onclick: () => { copyText(code); copied.textContent = 'Copied'; setTimeout(() => { copied.textContent = 'Copy'; }, 1400); } }, icon('copy'), copied),
      opts.save ? h('button', { type: 'button', title: 'Save this code to a file. An existing file is never replaced.', onclick: (e) => {
        if (!LIVE) return;
        const button = e.currentTarget, word = button.lastChild;
        button.disabled = true;
        Sim.saveCode(code, ALIAS[lang] || lang, (saved, error) => {
          button.disabled = false;
          word.textContent = saved ? 'Saved' : error ? 'Not saved' : 'Save…';
          button.title = saved ? `Saved as ${saved}` : error || button.title;
          if (saved || error) setTimeout(() => { word.textContent = 'Save…'; }, 2600);
        });
      } }, icon('down'), 'Save…') : null));
    card.append(h('pre', null, h('code', null, highlight(code, lang), opts.live ? h('span.caret') : null)));
    if (lines > FOLD_OVER && !opts.live && !opts.open) {
      card.classList.add('folded');
      const more = h('button.unfold', { type: 'button', onclick: () => { card.classList.remove('folded'); more.remove(); } }, icon('chev'), `Show all ${lines} lines`);
      card.append(more);
    }
    if (opts.cut) card.append(h('div.cut', null, icon('alert'), 'The reply stopped before the code ended, so this is incomplete.'));
    return card;
  }

  function inline(text, parent) {
    const re = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) parent.append(text.slice(last, m.index));
      const tok = m[0];
      parent.append(tok[0] === '`' ? h('code', null, tok.slice(1, -1)) : h('strong', null, tok.slice(2, -2)));
      last = m.index + tok.length;
    }
    if (last < text.length) parent.append(text.slice(last));
  }
  // The small, safe subset of markdown of bonsai/page.html, with code in cards.
  function renderMarkdown(text, box, opts = {}) {
    box.replaceChildren();
    const lines = text.replace(/\s+$/, '').split('\n');
    const isItem = (s) => /^\s*([-*+]|\d+[.)])\s+/.test(s);
    const isFence = (s) => /^\s*```/.test(s);
    let i = 0, lastBlock = null;
    while (i < lines.length) {
      const line = lines[i];
      if (isFence(line)) {
        const lang = line.trim().slice(3).trim();
        const code = [];
        i++;
        while (i < lines.length && !isFence(lines[i])) code.push(lines[i++]);
        const closed = i < lines.length;
        i++;
        lastBlock = codeCard(code.join('\n'), lang, { live: opts.live && !closed, cut: !closed && !opts.live, save: opts.save, bare: opts.bare });
        box.append(lastBlock);
      } else if (isItem(line)) {
        const list = h(/^\s*\d/.test(line) ? 'ol' : 'ul');
        while (i < lines.length && isItem(lines[i])) {
          const li = h('li');
          inline(lines[i].replace(/^\s*([-*+]|\d+[.)])\s+/, ''), li);
          list.append(li);
          i++;
        }
        lastBlock = list.lastChild;
        box.append(list);
      } else if (/^#{1,6}\s+/.test(line)) {
        lastBlock = h('p', null, h('strong', null, line.replace(/^#{1,6}\s+/, '')));
        box.append(lastBlock);
        i++;
      } else if (!line.trim()) {
        i++;
      } else {
        const p = h('p');
        let first = true;
        while (i < lines.length && lines[i].trim() && !isFence(lines[i]) && !isItem(lines[i]) && !/^#{1,6}\s+/.test(lines[i])) {
          if (!first) p.append(h('br'));
          inline(lines[i], p);
          first = false;
          i++;
        }
        lastBlock = p;
        box.append(p);
      }
    }
    if (opts.live && lastBlock && !lastBlock.classList.contains('code')) lastBlock.append(h('span.caret'));
  }

  // ------------------------------------------------------------------ chat

  function mountChat() {
    V.toolbar = h('header.toolbar');
    V.transcript = h('div.transcript.scroll', { tabIndex: -1 });
    V.dock = h('div.dock');
    $('#main').replaceChildren(V.toolbar, h('div.view', null, V.transcript, V.dock));
    buildDock();
    paintChat({ bottom: true });
  }

  function toolbar(title, meta) {
    return [
      h('button.iconbtn.lead-btn', { type: 'button', title: 'Show or hide the sidebar', 'aria-label': 'Sidebar', 'aria-pressed': String(S.sidebar),
        onclick: () => { S.sidebar = !S.sidebar; $('#sidebar').dataset.open = String(S.sidebar); } }, icon('panel-left')),
      h('h1', null, title), meta ? h('span.meta', null, meta) : null, h('span.grow'),
      h('button.iconbtn', { type: 'button', title: 'Show or hide the details', 'aria-label': 'Details', 'aria-pressed': String(S.inspector),
        onclick: (e) => { S.inspector = !S.inspector; e.currentTarget.setAttribute('aria-pressed', String(S.inspector)); renderInspector(); } }, icon('panel-right')),
    ].filter(Boolean);
  }

  function paintChatBar() {
    const st = S.chat.state, first = st.messages[0];
    V.toolbar.replaceChildren(...toolbar(st.title || (first ? first.content : 'New conversation'),
      first ? `${dayOf(first.created_at)} ${timeOf(first.created_at)} · ${plural(st.messages.length, 'message')}${st.archived ? ' · in the archive' : ''}` : ''));
  }
  function paintChat(opts = {}) {
    const st = S.chat.state;
    const first = st.messages[0];
    paintChatBar();
    paintTranscript(opts);
    paintDock();
  }

  const nearBottom = () => { const t = V.transcript; return t.scrollHeight - t.scrollTop - t.clientHeight < 90; };
  const toBottom = () => { V.transcript.scrollTop = V.transcript.scrollHeight; };

  function receipt(m) {
    const s = m.stats, row = h('div.receipt');
    const add = (text, cls, ic) => row.append(h('span' + (cls ? '.' + cls.split(' ').join('.') : ''), null, ic ? icon(ic) : null, text));
    const numbers = !cfg.look || cfg.look.numbers;      // a setting in the app: the numbers can be left out, what they flag stays
    if (s.model) add('abliterated model', 'flag');
    if (s.adapter) add('trained adapter', 'flag');
    if (s.think) add('thought first', 'flag');
    if (s.long) add('long reply, written in bursts', 'flag');
    if (numbers && has(s.read_tokens)) add(`read ${fmt(s.read_tokens)} tokens`);
    if (numbers && s.first_token_ms) add(`first token ${(s.first_token_ms / 1000).toFixed(2)} s`);
    if (numbers && s.reply_tokens && s.reply_ms) add(`${fmt(s.reply_tokens)} tokens at ${Math.round(s.reply_tokens / (s.reply_ms / 1000))}/s`);
    if (numbers && s.wall_ms) add(s.wall_ms > 90000 ? span(s.wall_ms / 1000) : `${(s.wall_ms / 1000).toFixed(1)} s`);
    if (numbers && has(s.energy_j)) add(`${fmt(s.energy_j)} J`);
    if (s.stop === 'limit') add('cut off at the reply limit', 'flag warn', 'alert');
    if (s.stop === 'interrupted') add('stopped', 'flag');
    if (s.trimmed) add('window trimmed after this', 'flag', 'trim');
    const copied = icon('copy');
    row.append(h('button.act', { type: 'button', title: 'Copy the reply', 'aria-label': 'Copy the reply',
      onclick: (e) => { copyText(m.content); e.currentTarget.replaceChildren(icon('check')); const b = e.currentTarget; setTimeout(() => b.replaceChildren(icon('copy')), 1400); } }, copied));
    return row;
  }

  function messageNode(m, fresh) {
    const node = h('div.msg.' + m.role + (fresh ? '.new' : ''), { 'data-id': m.id });
    const block = (on) => { const seg = I.window && I.window.querySelector(`.segm[data-id="${m.id}"]`); if (seg) seg.classList.toggle('linked', on); };
    node.addEventListener('pointerenter', () => block(true));
    node.addEventListener('pointerleave', () => block(false));
    if (m.role === 'user') {
      const asked = m.asked || {};
      node.append(h('div.bubble', null, m.content),
        h('div.when', null, timeOf(m.created_at), asked.think ? ' · think first' : '', asked.long ? ' · long reply' : ''));
      return node;
    }
    if (m.reasoning) node.append(reasoningNode(m.reasoning, false, m.stats));
    const body = h('div.body');
    renderMarkdown(m.content.trim(), body, { save: true });
    node.append(body);
    if (m.stats) {
      node.append(receipt(m));
      if (m.stats.stop === 'limit' && !m.stats.long) {
        node.append(h('div.notice', { style: { 'padding-left': '0', 'padding-bottom': '0' } },
          h('span', null, `A reply may run to ${fmt(cfg.budget.reply_max)} tokens. A long reply may run to ${fmt(cfg.budget.long_max)}.`),
          h('button', { type: 'button', onclick: () => askAgainLong(m) }, 'Ask again as a long reply')));
      }
    }
    return node;
  }
  function reasoningNode(text, open, stats) {
    const box = h('div.text', null, text);
    const tokens = stats && stats.reply_tokens ? ` · ${fmt(stats.reply_tokens)} tokens with the answer` : '';
    return h('details.reasoning', { open }, h('summary', null, icon('chev-right', 'chev'), icon('bulb'), 'Reasoning', h('span', { style: { color: 'var(--faint)' } }, `${tokens} · shown here, not stored`)), box);
  }
  function askAgainLong(m) {
    const msgs = S.chat.state.messages;
    const before = msgs[msgs.findIndex((x) => x.id === m.id) - 1];
    if (!before || S.chat.generating) return;
    V.input.value = before.content;
    S.chat.long = true;
    paintDock();
    autosize();
    V.input.focus();
  }

  function paintTranscript(opts = {}) {
    const stick = opts.bottom || nearBottom();
    const st = S.chat.state, msgs = st.messages, live = S.chat.live;
    if (tree) { tree.stop(); tree = null; }
    if (!msgs.length && !live) {
      const bits = h('pre.bits');
      tree = Bits.draw(bits, { still: Sim.STILL });
      V.transcript.replaceChildren(h('div.empty', null, bits,
        h('h2', null, 'A new conversation'),
        h('p', null, `The model reads its instructions and your recent turns, up to ${fmt(cfg.budget.window_high)} tokens. Everything you write is stored on this Mac and nowhere else.`),
        h('div.ways', null,
          S.uses.ask ? h('button.btn.ghost', { type: 'button', onclick: () => setMode('ask') }, icon('ask'), 'Ask about a file or folder') : null,
          S.uses.code ? h('button.btn.ghost', { type: 'button', onclick: () => setMode('code') }, icon('code'), 'Change a project') : null)));
      return;
    }
    const outside = msgs.filter((m) => !m.in_window), inside = msgs.filter((m) => m.in_window);
    const column = h('div.column' + (cfg.look && !cfg.look.margin ? '.plain' : ''));
    if (outside.length) {
      column.append(h('div.zone.outside', null, h('div.rail', { 'aria-hidden': 'true' }, h('span', null, 'stored')), outside.map((m) => messageNode(m))));
      column.append(h('div.boundary', { role: 'separator' }, icon('db'), 'Above: stored, but no longer in the model’s window'));
    }
    const zone = h('div.zone.inside', null, h('div.rail', { 'aria-hidden': 'true' }, h('span', null, 'in the window')),
      inside.map((m) => messageNode(m, opts.freshId === m.id)));
    if (live) zone.append(live.node);
    column.append(zone);
    V.transcript.replaceChildren(column);
    V.zone = zone;
    if (stick) toBottom();
  }

  function buildDock() {
    V.notice = h('div.notice', { hidden: true, role: 'status' });
    V.input = h('textarea', { rows: 1, placeholder: 'Message bonsai', 'aria-label': 'Message',
      oninput: () => { autosize(); V.send.disabled = !S.chat.generating && !V.input.value.trim(); },
      onkeydown: (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendMessage(V.input.value); } } });
    V.think = h('button.toggle', { type: 'button', title: 'Reason before answering. Slower, and uses several times the tokens. For this one message.',
      onclick: () => { S.chat.think = !S.chat.think; if (S.chat.think) S.chat.long = false; paintDock(); } }, icon('bulb'), 'Think first');
    V.long = h('button.toggle', { type: 'button', title: 'Allow one long reply, such as a whole program. It is written in short bursts with rests so the Mac stays cool, about three times slower.',
      onclick: () => { S.chat.long = !S.chat.long; if (S.chat.long) S.chat.think = false; paintDock(); } }, icon('long'), 'Long reply');
    V.hint = h('span.hint');
    V.send = h('button.send', { type: 'button', onclick: () => { if (S.chat.generating) stopReply(); else sendMessage(V.input.value); } });
    V.dock.replaceChildren(h('div.dock-inner', null, V.notice,
      h('div.composer', null, V.input, h('div.bar', null, V.think, V.long, V.hint, V.send)),
      h('div.under', null, 'Enter sends, Shift+Enter adds a line')));
    if (S.chat.prefill) { V.input.value = S.chat.prefill; S.chat.prefill = ''; }
    autosize();
  }
  function autosize() {
    const t = V.input;
    t.style.height = 'auto';
    t.style.height = Math.min(t.scrollHeight, 190) + 'px';
  }
  function paintDock() {
    const C = S.chat, busy = C.generating;
    V.think.setAttribute('aria-pressed', String(C.think));
    V.long.setAttribute('aria-pressed', String(C.long));
    V.think.disabled = V.long.disabled = busy;
    V.hint.textContent = C.think ? 'Slower, and several times the tokens' : C.long ? `Up to ${fmt(cfg.budget.long_max)} tokens, about three times slower` : '';
    V.send.replaceChildren(icon(busy ? 'stop' : 'up'));
    V.send.title = busy ? 'Stop the reply (⌘.)' : 'Send';
    V.send.setAttribute('aria-label', busy ? 'Stop' : 'Send');
    const run = liveRun();
    V.send.disabled = (!busy && !V.input.value.trim()) || !!run;
    V.input.disabled = busy || S.switching || !!run || (LIVE && !C.state.conversation_id);
    if (run) S.chat.notice = { text: `The model is at work on ${run.mode === 'ask' ? 'a question for the assistant' : 'a change for the coding agent'}. There is room for one copy of it in memory, so chat waits until that run ends.`, kind: 'info', icon: 'box', run: true,
      actions: [[run.mode === 'ask' ? 'Show the question' : 'Show the change', () => setMode(run.mode)]] };
    else if (S.chat.notice && S.chat.notice.run) S.chat.notice = null;
    paintNotice();
  }
  function paintNotice() {
    const n = S.chat.notice;
    V.notice.hidden = !n;
    if (!n) return;
    V.notice.className = 'notice' + (n.kind && n.kind !== 'info' ? ' ' + n.kind : '');
    V.notice.replaceChildren(icon(n.icon || (n.kind === 'crit' ? 'alert' : n.kind === 'warn' ? 'thermo' : 'info')), h('span', null, n.text),
      ...(n.actions || []).map(([label, act]) => h('button', { type: 'button', onclick: act }, label)));
  }

  function sendMessage(text, opts = {}) {
    const C = S.chat;
    if (C.generating || !text.trim() || S.switching || liveRun()) return;
    const think = opts.think !== undefined ? opts.think : C.think;
    const long = (opts.long !== undefined ? opts.long : C.long) && !think;
    C.think = C.long = false;            // both apply to one message
    C.notice = null;
    C.generating = true;
    C.asked = { think, long };
    C.sent = text;
    V.input.value = '';
    autosize();

    const body = h('div.body');
    const waiting = h('div.receipt', null, h('span', null, ticker(), think ? '  thinking' : '  reading'));
    const node = h('div.msg.assistant.new', null, body, waiting);
    const live = { node, body, waiting, answer: '', reasoning: '', box: null, painted: 0, pending: false };
    C.live = live;
    const paint = () => {
      live.pending = false;
      if (!C.live) return;
      const stick = nearBottom();
      if (live.reasoning && !live.box) {
        const d = reasoningNode('', true);
        node.insertBefore(d, body);
        live.box = d.querySelector('.text');
        live.details = d;
      }
      if (live.box) {
        live.box.textContent = live.reasoning;
        if (live.answer) live.details.open = false;
      }
      if (live.answer) { waiting.hidden = true; renderMarkdown(live.answer, body, { live: true }); }
      if (stick) toBottom();
      const now = performance.now();
      if (now - live.painted > 260) { live.painted = now; paintWindow(); paintStatus(); }
    };
    const onEvent = (ev) => {
      if ((ev.type === 'text' || ev.type === 'reasoning') && C.held) { C.held = false; C.notice = null; paintNotice(); paintStatus(); }
      if (ev.type === 'text') live.answer += ev.piece;
      else if (ev.type === 'reasoning') live.reasoning += ev.piece;
      else if (ev.type === 'notice') { C.notice = { text: ev.message, kind: ev.kind || 'info', icon: ev.icon }; C.held = !!ev.held; paintNotice(); paintStatus(); return; }
      else if (ev.type === 'done') { finishReply(ev); return; }
      else if (ev.type === 'error') { failReply(ev); return; }
      if (!live.pending) { live.pending = true; requestAnimationFrame(paint); }
    };
    C.handle = Sim.send(text, { think, long, fraction: opts.fraction, holdAfter: opts.holdAfter }, onEvent);
    C.state = Sim.state();
    paintChat({ bottom: true, freshId: C.state.messages[C.state.messages.length - 1].id });
    if (Sim.STILL) paint();
    renderSidebar();
    renderInspector();
  }
  function stopReply() { if (S.chat.handle) S.chat.handle.stop(); }
  // The reply did not come: the model server reported a problem, or the message was too long to send.
  function failReply(ev) {
    const C = S.chat;
    C.generating = false;
    C.handle = null;
    C.live = null;
    C.held = false;
    C.state = ev.state || Sim.state();
    C.notice = { text: ev.message, kind: 'crit' };
    const stored = C.state.messages.some((m) => m.role === 'user' && m.content === C.sent);
    paintChat({ bottom: true });
    if (!stored) { V.input.value = C.sent; autosize(); V.send.disabled = false; }      // nothing was kept: what was typed goes back to be changed
    renderSidebar();
    renderInspector();
    V.input.focus();
  }
  function finishReply(ev) {
    const C = S.chat;
    C.generating = false;
    C.handle = null;
    C.live = null;
    C.held = false;
    const left = ev.left || [];
    const settle = () => {
      C.state = ev.state;
      // a question comes before a remark: the trim is also seen in the meter and in the line across the transcript
      if (ev.offer) C.notice = readingOffer(ev.offer);
      else if (left.length) C.notice = { text: `${plural(left.length, 'older message')} left the model’s window to keep it small. They are still stored, above the line.`, kind: 'info', icon: 'trim' };
      else if (C.notice && C.notice.kind === 'info') C.notice = null;
      paintChat({ bottom: true });
      renderSidebar();
      renderInspector();
      V.input.focus();
    };
    // a trim: the blocks of the messages that go lift out of the meter first
    if (left.length && I.window && !Sim.STILL) {
      for (const id of left) { const seg = I.window.querySelector(`[data-id="${id}"]`); if (seg) seg.classList.add('leaving'); }
      setTimeout(settle, 620);
    } else settle();
  }

  // The model had been unloaded, and the reply waited while the conversation was read again. bonsai can keep what
  // the model has read on disk (bonsai/readings.py). Whether it does is the owner's to say, and the window asks
  // here, where the wait was just felt, until it has an answer; the answer is a setting, and Settings changes it.
  function readingOffer(offer) {
    const answer = (keep) => () => {
      Sim.set('chat', 'keep_reading', keep, (error) => {
        S.chat.notice = error ? { text: error, kind: 'crit' }
          : { text: keep === 'on' ? 'Kept from now on: a conversation you come back to is not read again. Settings, under Model, switches it off.'
              : 'Not kept. A conversation you come back to is read again, as this one was. Settings, under Model, switches it on.', kind: 'info', icon: keep === 'on' ? 'passed' : 'info' };
        if (V.notice) paintNotice();
      });
    };
    const waited = offer.seconds >= 1 ? ` for ${offer.seconds >= 10 ? Math.round(offer.seconds) : offer.seconds} s` : '';
    return { text: `That reply waited${waited} while the model read the conversation again (${fmt(offer.read_tokens)} tokens), because it had been unloaded. Keep what it has read on this Mac’s disk, so that it is not read again? The conversation itself is stored either way.`,
      kind: 'info', icon: 'db', offer: true, actions: [['Keep it', answer('on')], ['Read again each time', answer('off')]] };
  }

  // ------------------------------------------------------------------ ask and code: the form

  const FORM = {
    ask: {
      title: 'Ask about a file or folder',
      lede: 'The model never reads the whole text. It writes code to search it and reads only the pieces worth reading, so the size of the file does not matter.',
      empty: ['Drop a file or folder here, or choose one', 'Text files. Of a folder, hidden and dependency folders, links, binary files and files over 1 MB are left out.'],
      placeholder: 'What do you want to know?', go: 'Ask', recent: () => DATA.recentSources,
    },
    code: {
      title: 'Change a project',
      lede: 'The model works on a copy of the project in the box and can run the tests there. You are shown the changes as a diff, and nothing is written to your folder until you say so.',
      empty: ['Drop the project’s folder here, or choose it', 'A copy goes into the box. Your own files stay where they are and cannot be reached from there.'],
      placeholder: 'What should change? A sentence or two.', go: 'Start', recent: () => DATA.recentProjects,
    },
  };

  function mountForm(mode) {
    const s = S[mode], F = FORM[mode];
    const d = s.draft || (s.draft = blankDraft(mode));
    // A question is asked in one of the assistant's places and reads what is attached there; a change is made to one folder.
    const inPlace = mode === 'ask', scope = S.ask.scope, project = inPlace && scope !== 'general' ? projectOf(scope) : null;
    if (inPlace) { d.scope = scope; d.source = placeSource(scope); }
    const view = h('div.view.scroll');
    $('#main').replaceChildren(h('header.toolbar', null, toolbar(MODES.find((m) => m.id === mode).fresh)), view);
    // In the app the box is as Docker says it is; until Docker has answered, nothing is held back.
    const boxOk = () => (LIVE ? DATA.box.ready || DATA.box.known === false : !s.nobox);
    const go = h('button.btn.primary', { type: 'button', disabled: !(d.source && d.question.trim() && boxOk()), onclick: () => startRun(mode) }, F.go, h('kbd', { style: { color: 'inherit', opacity: '0.6' } }, '⌘↩'));
    const refresh = () => { go.disabled = !(d.source && d.question.trim() && boxOk()); };
    // The app asks the Mac's own dialog for a file or folder, or takes a path that is typed: a page in a
    // browser is not told where a file lives. `taken` gets what bonsai says the path holds.
    const taken = (source, error) => { if (source) { d.source = source; d.path = ''; } d.error = error || null; if (S.mode === mode && S[mode].draft === d) mountForm(mode); };
    const choose = (kind) => h('button.btn.small', { type: 'button', onclick: (e) => { e.currentTarget.disabled = true; if (inPlace) Sim.attachChosen(scope, kind, placed(d)); else Sim.choose(kind, mode, taken); } },
      icon(kind === 'folder' ? 'folder' : 'doc'), mode === 'code' ? 'Choose the folder…' : kind === 'folder' ? 'Choose a folder…' : 'Choose a file…');
    const typed = h('input.pathfield', { type: 'text', placeholder: 'or type its path', value: d.path || '', spellcheck: false, 'aria-label': 'The path of the file or folder',
      oninput: (e) => { d.path = e.target.value; },
      onkeydown: (e) => { if (e.key === 'Enter' && d.path.trim()) { e.preventDefault(); if (inPlace) Sim.attach(scope, d.path.trim(), placed(d)); else Sim.describe(d.path.trim(), mode, taken); } } });
    // What is attached to the place, one row each, and under them the row that attaches more.
    const own = inPlace ? ownSources(scope) : [];
    const attachedRows = own.map((x) => h('div.drop' + (x.missing ? '.gone' : ''), null, h('span.badge', null, icon(x.kind === 'folder' ? 'folder' : 'doc')),
      h('span.grow', null, h('div.name', null, sourceName(x)), h('div.what', null, x.missing ? 'Not there any more. It is left out until it is back.' : described(x)), h('div.path', null, x.path)),
      h('button.btn.small.ghost', { type: 'button', 'aria-label': `Remove ${x.name}`, onclick: () => Sim.detach(scope, x.id, placed(d)) }, 'Remove')));
    const attachMore = LIVE
      ? h('div.drop.empty-drop.here', null, h('span.badge', null, icon('down')),
          h('span.grow', null, h('div.name', null, own.length ? 'Attach another file or folder' : 'Attach a file or a folder'), h('div.what', null, F.empty[1]),
            h('div.pick', null, [choose('folder'), choose('file')], typed)))
      : h('button.drop.empty-drop', { type: 'button', onclick: () => Sim.attach(scope, null, placed(d)) },
          h('span.badge', null, icon('down')), h('span.grow', null, h('div.name', null, own.length ? 'Drop another file or folder here, or choose one' : F.empty[0]), h('div.what', null, F.empty[1])));
    // In General: the projects, each with the switch that lets General read it.
    const readInGeneral = inPlace && !project && DATA.projects.list.length ? h('div.read-in', null, h('h4', null, 'Projects read in General'),
      DATA.projects.list.map((p) => h('div.read-row', null, icon('folder'),
        h('button.name', { type: 'button', title: 'Open this project', onclick: () => setPlace(p.id) }, p.name),
        h('small', null, p.sources.length ? plural(p.sources.length, 'attachment') : 'nothing attached yet'),
        h('label.switch', { title: 'Read this project’s files in General too' }, h('input', { type: 'checkbox', checked: p.inGeneral, 'aria-label': `Read ${p.name} in General`,
          onchange: (e) => Sim.project({ do: 'general', id: p.id, on: e.target.checked }, placed(d)) }), h('span.track')))),
      h('p.note', null, 'A project that is switched on is read together with General’s own files. It goes one way: a question asked inside a project never reads General or another project.')) : null;
    // In a project: what it is about, whether General reads it, and its name.
    const about = project ? h('div.field', null, h('label', { htmlFor: 'project-note' }, 'What this project is about. The model is given this with every question asked here.'),
      h('textarea', { id: 'project-note', rows: 2, maxLength: 2000, placeholder: 'For example: my tax return for 2025. Amounts are in euros.', value: project.note,
        onchange: (e) => Sim.project({ do: 'note', id: project.id, note: e.target.value }, (error) => { if (error) placed(d)(error); }) })) : null;
    const renaming = project && d.renaming ? h('input.place-name.big', { type: 'text', value: project.name, maxLength: 60, spellcheck: false, 'aria-label': 'The project’s name',
      onkeydown: (e) => {
        if (e.key === 'Escape') { d.renaming = false; mountForm(mode); }
        if (e.key === 'Enter' && e.target.value.trim()) { e.preventDefault(); d.renaming = false; Sim.project({ do: 'rename', id: project.id, name: e.target.value }, placed(d)); }
      } }) : null;
    if (renaming) setTimeout(() => { if (renaming.isConnected) { renaming.focus(); renaming.select(); } }, 0);
    const manage = project ? h('div.place-acts', null,
      h('label.switch', { title: 'Read this project’s files in General too' }, h('input', { type: 'checkbox', checked: project.inGeneral, 'aria-label': 'Read in General',
        onchange: (e) => Sim.project({ do: 'general', id: project.id, on: e.target.checked }, placed(d)) }), h('span.track'), 'Read in General too'),
      h('span.grow'),
      h('button.btn.small.ghost', { type: 'button', onclick: () => { d.renaming = true; d.deleting = false; mountForm(mode); } }, 'Rename'),
      d.deleting
        ? h('button.btn.small.danger', { type: 'button', onclick: () => Sim.project({ do: 'delete', id: project.id }, (error) => { if (error) { placed(d)(error); return; } setPlace('general'); }) }, 'Delete it: sure?')
        : h('button.btn.small.ghost', { type: 'button', title: 'The files stay where they are. The questions asked here stay too, and are listed under General.', onclick: () => { d.deleting = true; mountForm(mode); } }, 'Delete project')) : null;
    const drop = inPlace ? [attachedRows, attachMore] : d.source
      ? h('div.drop', null, h('span.badge', null, icon(d.source.kind === 'folder' ? 'folder' : 'doc')),
          h('span.grow', null, h('div.name', null, sourceName(d.source)), h('div.what', null, described(d.source)), h('div.path', null, d.source.path)),
          h('button.btn.small.ghost', { type: 'button', onclick: () => { d.source = null; mountForm(mode); } }, 'Change'))
      : LIVE
        ? h('div.drop.empty-drop.here', null, h('span.badge', null, icon('down')),
            h('span.grow', null, h('div.name', null, mode === 'code' ? 'Choose the project’s folder' : 'Choose a file or a folder'), h('div.what', null, F.empty[1]),
              h('div.pick', null, mode === 'code' ? choose('folder') : [choose('folder'), choose('file')], typed)))
        : h('button.drop.empty-drop', { type: 'button', onclick: () => { d.source = F.recent()[0]; mountForm(mode); } },
            h('span.badge', null, icon('down')), h('span.grow', null, h('div.name', null, F.empty[0]), h('div.what', null, F.empty[1])));
    const question = h('textarea', { rows: 3, placeholder: F.placeholder, 'aria-label': F.placeholder, value: d.question,
      oninput: (e) => { d.question = e.target.value; refresh(); },
      onkeydown: (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); startRun(mode); } } });
    const pick = (label, key, choices, title) => h('span.option', { title }, label,
      h('span.seg', { role: 'group', 'aria-label': label }, choices.map(([value, text]) =>
        h('button', { type: 'button', 'aria-pressed': String(d[key] === value), onclick: () => { d[key] = value; mountForm(mode); } }, text))));
    const limits = mode === 'ask' ? cfg.ask : cfg.code;
    // The model of a run: the first model file with or without the adapter, or the second file, if the config names one that is there.
    const models = [];
    if (!LIVE || S.chat.state.adapter.available) models.push(['adapter', 'Trained adapter']);
    models.push(['plain', 'Plain']);
    if (other().available) models.push(['other', 'Abliterated']);
    const chosen = d.abliterated ? 'other' : d.adapter ? 'adapter' : 'plain';
    const model = models.length < 2 ? null : h('span.option', { title: 'The same model either way: with bonsai’s training loaded on top of it, as it was downloaded, or (if this Mac has that file) with its refusals taken out.' }, 'Model',
      h('span.seg', { role: 'group', 'aria-label': 'Model' }, models.map(([value, text]) =>
        h('button', { type: 'button', 'aria-pressed': String(chosen === value), onclick: () => { d.adapter = value === 'adapter'; d.abliterated = value === 'other'; mountForm(mode); } }, text))));
    const title = !inPlace ? F.title : project ? project.name : 'Ask your assistant';
    const lede = !inPlace ? F.lede : project
      ? 'A question asked here is answered from this project’s files and from nothing else.'
      : 'It answers from the files and folders attached here, and from the projects switched on below. The model never reads the whole text: it writes code to search it and reads only the pieces worth reading.';
    const form = h('div.runform', null,
      renaming || h('h2', null, title), h('p.lede', null, lede), manage, about, drop, readInGeneral,
      d.error ? h('div.turn-note.warn', { role: 'alert' }, icon('alert'), d.error) : null,
      h('div.field', null, question),
      mode === 'code' ? h('div.field.inline', null, h('label', { htmlFor: 'test-command' }, 'Tests are run with'),
        h('input', { id: 'test-command', placeholder: 'pytest', value: d.test, spellcheck: false, oninput: (e) => { d.test = e.target.value; } })) : null,
      h('div.options', null,
        model,
        pick('Pace', 'pace', [['cool', 'Cool'], ['fast', 'Fast']], 'Cool: bursts of 1 s with 2 s of rest for each, and held above 75 °C. Fast: flat out, about three times quicker, and the Mac gets hot.'),
        h('span.option', null, h('span.chip.plain', { title: 'Change these in Settings' }, icon('clock'), `${limits.max_turns} turns · ${limits.max_minutes} min at most`))),
      d.abliterated ? h('p.note', null, 'The model with its refusals taken out. Nothing about it has been measured here. What it writes runs in the same box, and a change is shown to you before anything is written.')
      : mode === 'ask'
        ? h('p.note', null, d.adapter
            ? 'The model with bonsai’s adapter: trained to work through long text in this loop, by writing code and reading only the pieces it needs.'
            : 'The model as it was downloaded, without bonsai’s training.')
        : h('p.note', null, d.adapter ? 'The adapter was trained for questions over long text, not for changing code.' : 'No adapter has been trained for changing code yet, so the plain model is the start.'),
      (V.boxCallout = boxCallout(mode)),
      h('div.go', null, h('p.note', null, mode === 'ask' ? 'The text stays on this Mac. It goes into the box over a pipe, and the box has no network.' : 'A copy of the project goes into the box. The box has no network and none of this Mac’s folders.'), go),
      (inPlace ? own.length : d.source) || !F.recent().length ? null : h('div.recent', null, h('h4', null, 'Recent'), F.recent().map((r) =>
        h('button', { type: 'button', onclick: () => { if (inPlace) Sim.attach(scope, r.path, placed(d)); else { d.source = r; mountForm(mode); } } }, icon(r.kind === 'folder' ? 'folder' : 'doc'), sourceName(r), h('small', null, r.path)))));
    view.append(form);
    V = { ...V, view, formGo: refresh };
  }

  // What the form says about the box: that it is locked down, or what stands in the way of a run.
  function boxCallout(mode) {
    const s = S[mode], box = DATA.box;
    const who = mode === 'ask' ? 'The assistant' : 'The coding agent';
    const again = () => { if (S.mode === mode && !S[mode].id && !S[mode].live) mountForm(mode); renderInspector(); };
    if (!LIVE) {
      return !s.nobox
        ? h('div.callout.good', null, icon('shield'), h('div.grow', null, h('b', null, 'The box is locked down. '), `${box.checks.length} of ${box.checks.length} checks held ${box.checked}. `,
            'It is tested again before any code the model writes is run.'),
            h('button.btn.small.ghost', { type: 'button', onclick: () => openLayer({ kind: 'box' }) }, 'The box'))
        : h('div.callout.crit', null, icon('alert'), h('div.grow', null, h('b', null, 'Docker is not running. '),
            `${who} needs the box, and the box is a Docker container. Chat works without it.`,
            h('div.acts', null, h('button.btn.small.primary', { type: 'button', onclick: () => { s.nobox = false; mountForm(mode); } }, 'Start Docker'),
              h('button.btn.small.ghost', { type: 'button' }, 'Check again'))));
    }
    const busy = (button, label) => { button.disabled = true; button.replaceChildren(ticker(3), label); };
    const look = h('button.btn.small.ghost', { type: 'button', onclick: (e) => { busy(e.currentTarget, 'Asking Docker'); Sim.refreshBox().then(again); } }, 'Check again');
    if (box.known === false) return h('div.callout', null, ticker(3), h('div.grow', null, 'Asking Docker whether the box can be used…'));
    if (box.ready) {
      const held = box.checks.filter((c) => c.ok).length;
      return h('div.callout.good', null, icon('shield'), h('div.grow', null, h('b', null, box.checks.length && held === box.checks.length ? 'The box is locked down. ' : 'The box is ready. '),
        box.checks.length ? `${held} of ${box.checks.length} checks held ${boxChecked()}. It is tested again before any code the model writes is run.`
          : 'It is tested before any code the model writes is run: no code gets in unless every check holds.'),
        h('button.btn.small.ghost', { type: 'button', onclick: () => openLayer({ kind: 'box' }) }, 'The box'));
    }
    const needs = `${who} needs the box, and the box is a Docker container. Chat works without it.`;
    if (!box.installed) return h('div.callout.crit', null, icon('alert'), h('div.grow', null, h('b', null, 'Docker is not installed. '), needs, h('div.acts', null, getDocker(), look)));
    if (!box.running) {
      return h('div.callout.crit', null, icon('alert'), h('div.grow', null, h('b', null, 'Docker is not running. '), needs,
        h('div.acts', null, h('button.btn.small.primary', { type: 'button', onclick: (e) => { busy(e.currentTarget, 'Starting Docker'); Sim.startDocker((error) => { if (error) s.draft && (s.draft.error = error); again(); }); } }, 'Start Docker'), look)));
    }
    if (!box.built) {
      return h('div.callout.warn', null, icon('info'), h('div.grow', null, h('b', null, 'The box’s image is not built yet. '), 'Building it takes about a minute and is the one step that uses the internet: it downloads Python for the box.',
        h('div.acts', null, h('button.btn.small.primary', { type: 'button', onclick: (e) => { busy(e.currentTarget, 'Building, about a minute'); Sim.buildBox((error) => { if (error) s.draft && (s.draft.error = error); again(); }); } }, 'Build the image'), look)));
    }
    return h('div.callout.crit', null, icon('alert'), h('div.grow', null, h('b', null, 'The box cannot be used. '), box.why, h('div.acts', null, look)));
  }

  // A new run. In the app bonsai starts it; in the prototype it is played from a sample, the one whose
  // source was chosen, or the first.
  function startRun(mode) {
    const s = S[mode], d = s.draft;
    if (!d || !d.source || !d.question.trim() || (!LIVE && s.nobox) || S.chat.generating || liveRun()) return;
    if (LIVE) {
      const limits = mode === 'ask' ? cfg.ask : cfg.code;
      const run = { id: mode + '-starting', day: 'Today', when: 'now', saved: '', source: d.source, scope: mode === 'ask' ? { id: d.scope, name: placeName(d.scope) } : null, question: d.question.trim(), adapter: d.adapter, model: d.abliterated ? other().file : null, pace: d.pace, maxTurns: limits.max_turns, turns: [], result: null };
      runsOf(mode).unshift(run);
      s.draft = null;
      followRun(mode, run, 0, (emit) => Sim.begin(mode, d, emit), d);
      return;
    }
    const sample = runsOf(mode).find((r) => r.source.name === d.source.name) || runsOf(mode)[0];
    const run = { ...structuredClone(sample), id: mode + '-new', day: 'Today', when: 'now', source: d.source, scope: mode === 'ask' ? { id: d.scope, name: placeName(d.scope) } : null, question: d.question.trim(), adapter: d.adapter, pace: d.pace };
    runsOf(mode).unshift(run);
    s.draft = null;
    playRun(mode, run, 0);
  }
  // A run on the page while it goes on. `begin` starts whatever reports it and gives back a handle to stop it with.
  function followRun(mode, run, from, begin, draft) {
    const s = S[mode];
    if (mode === 'ask') s.scope = placeOf(run);
    s.id = run.id;
    s.refused = false;
    const live = { run, running: true, turns: run.turns.slice(0, from).map((t, i) => ({ ...t, n: i + 1 })), turn: LIVE ? 0 : from + 1, of: run.maxTurns, text: '', seconds: 0, rested: 0, result: null, subs: 0, cur: null, phase: '', held: null, draft };
    s.live = live;
    S.mode = mode;
    render();
    live.handle = begin((ev) => onRunEvent(mode, live, ev));
    if (Sim.STILL) paintRun(mode);
  }
  function playRun(mode, run, from) { followRun(mode, run, from, (emit) => Sim.play(run, { from }, emit)); }

  // What a run reports, one event at a time (bonsai/rlm.py::run, as bonsai/runs.py passes it on). A turn is
  // put together here from its pieces: the reply as it is written, its numbers, the sub-calls of its
  // block, and what the block printed.
  function onRunEvent(mode, live, ev) {
    const s = S[mode];
    if (s.live !== live) return;
    if (ev.type === 'started') {
      live.run.id = ev.id;                       // bonsai has taken the run: it has a number now
      s.id = ev.id;
      renderSidebar();
    } else if (ev.type === 'refused') {
      // it was not started: back to the form, with what was typed and the reason
      const list = runsOf(mode);
      if (list.includes(live.run)) list.splice(list.indexOf(live.run), 1);
      s.live = null;
      s.id = null;
      s.draft = { ...(live.draft || blankDraft(mode)), error: ev.message };
      Sim.refreshBox();
      render();
    } else if (ev.type === 'phase') {
      live.phase = ev.text;
      paintProgress(mode);
      paintStatus();
    } else if (ev.type === 'notice') {
      live.held = ev.message;                    // held still to cool down: said where the turn is said, until the model writes again
      paintProgress(mode);
    } else if (ev.type === 'turn' || ev.type === 'limit') {
      live.cur = { n: live.turns.length + 1, limit: ev.type === 'limit' ? ev.stop : null, raw: '', subsSeen: 0, done: false };
      live.phase = '';
      if (ev.type === 'turn') { live.turn = ev.turn; live.of = ev.of; }
      paintRun(mode);
      paintStatus();
    } else if (ev.type === 'text') {
      if (!live.cur) return;
      live.held = null;
      live.cur.raw += ev.piece;
      paintLiveTurn(mode);
    } else if (ev.type === 'clock') {
      live.seconds = ev.seconds;
      live.rested = ev.rested;
      paintProgress(mode);
    } else if (ev.type === 'reply') {
      if (!live.cur) return;
      Object.assign(live.cur, { tokens: ev.reply_tokens, seconds: ev.wall_ms / 1000, read: ev.read_tokens, reused: ev.reused_tokens, watts: ev.watts, cpu: ev.cpu, replied: true });
      paintLiveTurn(mode);
    } else if (ev.type === 'sub') {
      if (!live.cur) return;
      live.cur.subsSeen += 1;
      live.subs += 1;
      live.cur.subIn = (live.cur.subIn || 0) + ev.prompt_tokens;
      live.cur.subOut = (live.cur.subOut || 0) + ev.reply_tokens;
      live.cur.subSeconds = (live.cur.subSeconds || 0) + ev.wall_ms / 1000;
      paintLiveTurn(mode);
      renderInspector();
    } else if (ev.type === 'output') {
      if (!live.cur) return;
      const c = live.cur, parts = splitReply(c.raw);
      const turn = { n: c.n, says: parts.says, code: parts.code, out: ev.text || '', more: ev.more || 0, tokens: c.tokens, seconds: c.seconds, read: c.read, reused: c.reused, watts: c.watts, cpu: c.cpu };
      if (c.limit) turn.limit = c.limit;
      if (ev.tests) turn.tests = ev.tests;
      if (ev.told) turn.told = true;
      if (c.subsSeen) turn.subs = { count: c.subsSeen, in: c.subIn, out: c.subOut, seconds: c.subSeconds };
      live.turns.push(turn);
      live.cur = null;
      paintRun(mode);
      renderInspector();
    } else if (ev.type === 'result') {
      live.running = false;
      live.result = ev.result;
      live.cur = null;
      live.held = null;
      if (ev.run) {
        // the run as bonsai saved it: its number, where it is kept, and its turns as they will be read again
        Object.assign(live.run, ev.run);
        live.turns = ev.run.turns.map((t, i) => ({ ...t, n: i + 1 }));
        s.id = live.run.id;
      } else {
        live.run.result = ev.result;
        if (LIVE || ev.result.stop === 'interrupted') live.run.turns = live.turns;
      }
      paintRun(mode, { top: true });
      renderSidebar();
      renderInspector();
      if (LIVE) { paintStatus(); if (S.mode === 'chat' && V.dock) paintDock(); }
    }
  }

  // ------------------------------------------------------------------ ask and code: a run

  function mountRun(mode) {
    const s = S[mode];
    const run = (s.live && s.live.run) || runsOf(mode).find((r) => r.id === s.id);
    if (!run) { mountForm(mode); return; }
    const view = h('div.view.scroll');
    $('#main').replaceChildren(h('header.toolbar', null, toolbar(run.question, `${sourceName(run.source)}`)), view);
    V = { ...V, view, run };
    paintRun(mode, { top: !(s.live && s.live.running) });
  }

  // Split a reply into what the model said and the block it wants run, also while it is being written.
  function splitReply(raw) {
    const at = raw.indexOf('```repl');
    if (at < 0) return { says: raw, code: null, closed: false };
    const rest = raw.slice(at + 7).replace(/^\n/, '');
    const end = rest.indexOf('\n```');
    return { says: raw.slice(0, at).trim(), code: end < 0 ? rest : rest.slice(0, end), closed: end >= 0 };
  }

  function turnNode(t, opts = {}) {
    const node = h('div.turn' + (opts.live ? '.live' : '') + (t.limit ? '.limit' : '') + (opts.closed ? '.closed' : '') + (opts.fresh ? '.new' : ''));
    const numbers = [];
    if (t.tokens) numbers.push(`${fmt(t.tokens)} tokens in ${span(t.seconds)}`);
    if (t.read !== undefined && t.tokens) numbers.push(`read ${fmt(t.read)} new, ${fmt(t.reused)} from the cache`);
    if (t.watts && t.tokens) numbers.push(`${t.watts} W, ${t.cpu} °C`);
    const title = t.limit ? `Out of ${t.limit === 'time limit' ? 'time' : 'turns'}` : `Turn ${t.n}`;
    const submits = /answer\["ready"\]\s*=\s*True/.test(t.code || '');
    const gist = t.limit ? 'One more request, for the best answer so far.' : (t.says || '').split('\n')[0] || (submits ? 'The answer is submitted.' : (t.code || '').split('\n')[0]);
    node.append(h('span.n', null, t.limit ? icon('alert') : String(t.n)));
    node.append(h('div.turn-head', null, h('b', null, title), h('span.numbers', null, numbers.join(' · ')),
      opts.live ? null : h('button', { type: 'button', title: 'Show or hide this turn', 'aria-label': 'Show or hide this turn', onclick: () => node.classList.toggle('closed') }, icon('chev'))),
      (() => { const g = h('div.gist'); inline(gist, g); return g; })());
    const body = h('div.turn-body');
    if (t.limit) body.append(h('div.turn-note.warn', null, icon('info'), 'One more request, for the best answer from what it had found so far.'));
    if (t.says) { const says = h('div.says'); renderMarkdown(t.says, says, { live: opts.live && t.code === null, bare: true }); body.append(says); }
    if (t.code !== null && t.code !== undefined) body.append(codeCard(t.code, 'repl', { live: opts.live && !t.closed, open: opts.live }));
    const subs = t.subs ? t.subs.count : t.subsSeen;
    if (subs) {
      const s = t.subs || { in: t.subIn, out: t.subOut, seconds: t.subSeconds };
      body.append(h('div.subcall', null, icon('sub'), subs === 1 ? 'The code asked the model about a piece of text' : `The code asked the model about ${subs} pieces of text`,
        h('span.numbers', null, `${fmt(s.in)} tokens in, ${fmt(s.out)} out, ${span(s.seconds)}`)));
    }
    if (t.out !== undefined && !opts.live) {
      if (t.out) {
        const failed = t.tests === 'failed';
        body.append(h('div.out', null, h('div.out-bar', null, icon('box'), 'In the box',
          t.tests ? h('span.chip.' + (failed ? 'crit' : 'good'), { style: { 'margin-left': 'auto', height: '20px' } }, icon(failed ? 'failed' : 'passed'), failed ? 'tests: not all passed' : 'tests passed') : null),
          h('pre', null, t.out.replace(/\n+$/, '')), t.more ? h('div.more', null, `… ${fmt(t.more)} more lines`) : null));
      } else if (t.code && /answer\["ready"\]\s*=\s*True/.test(t.code)) {
        body.append(h('div.turn-note', null, icon('check'), 'The answer was submitted.'));
      } else if (t.code === null || t.told) {
        body.append(h('div.turn-note', null, icon('info'), t.told ? 'The reply held no block of code that could be run, so nothing ran. The model was told.' : 'The reply held no block of code, so nothing ran.'));
      } else {
        body.append(h('div.turn-note', null, icon('info'), 'The block printed nothing.'));
      }
    }
    node.append(body);
    return node;
  }

  function summaryLine(r) {
    const parts = [plural(r.turns, 'turn') + (r.at_limit ? ' and one request for a best answer' : ''), `${plural(r.blocks, 'block')} run in the box`, plural(r.sub_calls, 'sub-call'),
      `${fmt(r.tokens.written)} tokens written`, `${span(r.seconds)}${r.rested ? `, ${span(r.rested)} of that resting` : ''}`];
    if (r.hottest) parts.push(`hottest ${r.hottest} °C`);
    return parts.join(' · ');
  }
  const NO_ANSWER = {
    repeating: 'No answer. The model kept writing nearly the same thing turn after turn, so the run was stopped.',
    'turn limit': 'No answer: the run was out of turns.',
    'time limit': 'No answer: the run was out of time.',
    interrupted: 'Stopped before the model had finished.',
    'box stopped': 'No answer: the box stopped.', 'model error': 'No answer: the model server reported an error.', 'sub-call limit': 'No answer: the run was out of sub-calls.',
    'not started': 'The run could not be started.',
  };

  function runChips(run) {
    return h('div.chips', null,
      h('span.chip', { title: `${run.source.path || 'What is attached there'}: ${described(run.source)}` }, icon(sourceIcon(run.source)),
        [sourceName(run.source), run.source.kind === 'folder' && has(run.source.files) ? plural(run.source.files, 'file') : null, has(run.source.chars) ? `${fmt(run.source.chars)} characters` : null].filter(Boolean).join(' · ')),
      h('span.chip.plain', run.model ? { title: run.model } : null, run.model ? [icon('flag'), 'abliterated model'] : run.adapter ? [icon('adapter'), 'trained adapter'] : 'plain model'),
      h('span.chip.plain', null, run.pace === 'fast' ? 'flat out' : 'paced, to stay cool'));
  }

  function paintRun(mode, opts = {}) {
    const s = S[mode], live = s.live, view = V.view, run = (live && live.run) || V.run;
    if (!view || !run) return;
    const stick = !opts.top && view.scrollHeight - view.scrollTop - view.clientHeight < 120;
    const result = live ? live.result : run.result;
    const turns = live ? live.turns : run.turns.map((t, i) => ({ ...t, n: i + 1 }));
    const box = h('div.run');
    box.append(h('div.run-head', null, h('div.question', null, run.question), runChips(run)));
    if (live && live.running) {
      V.progress = h('div.progress', { role: 'status' });
      box.append(V.progress);
    }
    if (result) box.append(mode === 'code' ? changeCard(mode, run, result) : answerCard(mode, run, result));
    const steps = h('div');
    const done = !!result;
    if (turns.length || (live && live.cur)) {
      const head = h('div.steps-head', null, done ? 'How it got there' : 'The run so far');
      if (done && turns.length > 1) {
        let open = false;
        const toggle = h('button', { type: 'button', onclick: () => { open = !open; steps.querySelectorAll('.turn').forEach((n) => n.classList.toggle('closed', !open)); toggle.lastChild.textContent = open ? 'Fold all' : 'Unfold all'; } }, icon('chev'), h('span', null, 'Unfold all'));
        head.append(toggle);
      }
      box.append(head);
    }
    turns.forEach((t) => steps.append(turnNode(t, { closed: done })));
    V.liveTurn = null;
    if (live && live.cur) { V.liveSlot = h('div'); steps.append(V.liveSlot); }
    box.append(steps);
    if (result) box.append(h('p.path', { style: { 'padding-left': '38px', 'margin-top': '4px' } }, `Saved: ${run.saved}`));
    view.replaceChildren(box);
    if (live && live.running) paintProgress(mode);
    if (live && live.cur) paintLiveTurn(mode);
    if (opts.top) view.scrollTop = 0; else if (stick) view.scrollTop = view.scrollHeight;
  }
  function paintProgress(mode) {
    const live = S[mode].live;
    if (!V.progress || !live) return;
    const limit = (mode === 'ask' ? cfg.ask : cfg.code).max_minutes * 60;
    const paced = live.run.pace !== 'fast';
    V.progress.replaceChildren(ticker(), h('span.what', null, live.held || (live.cur && live.cur.limit ? 'One more request' : live.turn ? `Turn ${live.turn} of ${live.of}` : live.phase || 'Starting')),
      h('span.numbers', null, `${mmss(live.seconds)} of ${mmss(limit)}${live.subs ? ` · ${plural(live.subs, 'sub-call')}` : ''}`),
      h('span.pace', { title: paced ? 'The model works in bursts of 1 s and rests 2 s for each, so the Mac stays cool.' : 'The model runs flat out.' },
        icon(paced ? 'pause' : 'bolt'), paced ? `paced · ${mmss(live.rested)} resting` : 'flat out'),
      h('button.btn.small', { type: 'button', title: 'Stop the run (⌘.)', onclick: () => live.handle && live.handle.stop() }, icon('stop'), 'Stop'));
    if (I.limits) I.limits.replaceChildren(...limitRows(mode));
  }
  function paintLiveTurn(mode) {
    const live = S[mode].live;
    if (!V.liveSlot || !live || !live.cur) return;
    const view = V.view;
    const stick = view.scrollHeight - view.scrollTop - view.clientHeight < 140;
    const parts = splitReply(live.cur.raw);
    V.liveSlot.replaceChildren(turnNode({ ...live.cur, says: parts.says, code: parts.code, closed: parts.closed || live.cur.replied }, { live: true }));
    if (stick) view.scrollTop = view.scrollHeight;
  }

  function answerCard(mode, run, r) {
    const again = () => { S[mode].id = null; S[mode].live = null; S[mode].draft = { source: run.source, question: '', adapter: run.adapter, abliterated: !!run.model && other().available, pace: run.pace, test: '' }; render(); };
    if (r.answer === null) {
      return h('div.answer.none', null, h('div.label', null, icon('info'), 'No answer'), h('div.text', null, NO_ANSWER[r.stop] || `No answer (${r.stop}).`),
        r.error ? h('div.why', null, r.error) : null,
        h('div.foot', null, h('div.sum', null, summaryLine(r)),
          run.adapter ? h('button.btn.small', { type: 'button', onclick: () => { again(); S[mode].draft.question = run.question; S[mode].draft.adapter = false; render(); } }, 'Ask again with the plain model') : null,
          h('button.btn.small.ghost', { type: 'button', onclick: again }, `Ask something else about ${sourceName(run.source)}`)));
    }
    const copied = h('span', null, 'Copy');
    return h('div.answer', null,
      h('div.label', null, 'Answer', r.at_limit ? h('span.chip.warn', null, icon('alert'), 'a best guess') : null),
      h('div.text' + (r.answer.length > 90 ? '.long' : ''), null, r.answer),
      r.at_limit ? h('div.why', null, `The run was out of ${r.stop === 'time limit' ? 'time' : 'turns'} before the model had submitted an answer, so it was asked once for the best one it had.`) : null,
      h('div.foot', null, h('div.sum', null, summaryLine(r)),
        h('button.btn.small.ghost', { type: 'button', onclick: () => { copyText(r.answer); copied.textContent = 'Copied'; setTimeout(() => { copied.textContent = 'Copy'; }, 1400); } }, icon('copy'), copied),
        h('button.btn.small', { type: 'button', onclick: again }, `Ask something else about ${sourceName(run.source)}`)));
  }

  // ------------------------------------------------------------------ code: the change, as a diff

  function parsePatch(text) {
    const files = [];
    let file = null, hunk = null, o = 0, n = 0;
    for (const line of text.replace(/\n$/, '').split('\n')) {
      if (line.startsWith('diff --git ')) { file = { path: line.split(' b/').pop(), kind: 'M', hunks: [], added: 0, removed: 0 }; files.push(file); hunk = null; }
      else if (!file) continue;
      else if (!hunk && line.startsWith('new file mode')) file.kind = 'A';
      else if (!hunk && line.startsWith('deleted file mode')) file.kind = 'D';
      else if (!hunk && (line.startsWith('--- ') || line.startsWith('+++ '))) continue;
      else if (line.startsWith('@@')) {
        const m = /@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
        o = Number(m[1]); n = Number(m[2]);
        hunk = { header: line, lines: [] };
        file.hunks.push(hunk);
      } else if (hunk) {
        if (line.startsWith('+')) { hunk.lines.push({ t: '+', text: line.slice(1), n: n++ }); file.added++; }
        else if (line.startsWith('-')) { hunk.lines.push({ t: '-', text: line.slice(1), o: o++ }); file.removed++; }
        else if (!line.startsWith('\\')) hunk.lines.push({ t: ' ', text: line.slice(1), o: o++, n: n++ });
      }
    }
    return files;
  }

  function changeCard(mode, run, r) {
    const s = S[mode];
    const files = parsePatch(r.diff || '');
    const again = () => { s.id = null; s.live = null; s.draft = { source: run.source, question: run.question, adapter: run.adapter, abliterated: !!run.model && other().available, pace: run.pace, test: '' }; render(); };
    if (!files.length) {
      return h('div.answer.none', null, h('div.label', null, icon('info'), 'Nothing to review'),
        h('div.text', null, r.stop === 'interrupted' ? 'Stopped before the model had changed anything.' : `Nothing was changed in the copy. The model did not finish (${r.stop}).`),
        h('div.foot', null, h('div.sum', null, summaryLine(r)), h('button.btn.small', { type: 'button', onclick: again }, 'Try again with more turns')));
    }
    const added = files.reduce((k, f) => k + f.added, 0), removed = files.reduce((k, f) => k + f.removed, 0);
    const kinds = [['M', 'changed'], ['A', 'added'], ['D', 'deleted']].map(([k, word]) => [files.filter((f) => f.kind === k).length, word]).filter(([c]) => c);
    const tests = files.filter((f) => /test/i.test(f.path)).map((f) => f.path);
    const passed = r.tests && r.tests.includes('every test passed');
    const card = h('div.review-card');
    const state = r.applied ? h('span.chip.good', null, icon('check'), 'written to your folder') : s.refused ? h('span.chip.crit', null, icon('alert'), 'not written') : h('span.chip.plain', null, icon('lock'), 'not written yet');
    card.append(h('div.review-top', null,
      h('div.label', null, 'Changes in the copy', state),
      h('div.summary', null, r.answer || (r.stop === 'interrupted' ? 'Stopped before the model had finished. This is what the copy looked like then.' : `The model did not finish (${r.stop}). This is what the copy looked like then.`)),
      h('div.facts', null,
        h('span.chip', null, kinds.map(([c, word]) => `${c} ${word}`).join(', ')),
        h('span.chip', null, h('span', { style: { color: 'var(--accent-ink)' } }, `+${added}`), h('span', { style: { color: 'var(--crit-ink)' } }, `−${removed}`), 'lines'),
        r.tests ? h('span.chip.' + (passed ? 'good' : 'crit'), { title: 'The tests were run once more by bonsai on the copy as it now is.' }, icon(passed ? 'passed' : 'failed'), 'tests, run once more: ' + r.tests.replace(/^exit code \d+: /, '')) : h('span.chip.plain', null, 'tests not run')),
    ));
    if (tests.length || r.skipped.length || r.leftOut.length) {
      card.append(h('div.review-warn', null,
        tests.length ? h('div.turn-note.warn', null, icon('alert'), `The change touches test files (${tests.join(', ')}). Read those parts with care.`) : null,
        r.skipped.map(([path, why]) => h('div.turn-note', null, icon('info'), `Not taken over: ${path} (${why})`)),
        r.leftOut.map((path) => h('div.turn-note', null, icon('info'), `Left out, not a change this run could have made: ${path}`))));
    }
    const body = h('div.diff-body');
    const show = (file) => {
      list.querySelectorAll('button').forEach((b) => b.setAttribute('aria-current', String(b.dataset.path === file.path)));
      const table = h('div.diff-table', { role: 'table', 'aria-label': `Changes to ${file.path}` });
      for (const hunk of file.hunks) {
        table.append(h('div.hunk', null, hunk.header));
        for (const ln of hunk.lines) {
          const cls = ln.t === '+' ? '.add' : ln.t === '-' ? '.del' : '';
          table.append(h('div.ln' + cls, null, ln.o || ''), h('div.ln' + cls, null, ln.n || ''), h('div.sg' + cls, null, ln.t === ' ' ? '' : ln.t === '-' ? '−' : '+'), h('div' + cls, null, ln.text || ' '));
        }
      }
      body.replaceChildren(h('div.diff-file-head', null, h('span.mono', null, file.path),
        /test/i.test(file.path) ? h('span.tag', null, icon('alert'), 'a test file') : null), table);
    };
    const list = h('div.diff-files', { role: 'group', 'aria-label': 'Changed files' }, files.map((f) =>
      h('button', { type: 'button', 'data-path': f.path, title: f.path, onclick: () => show(f) },
        h('span.kind.' + f.kind, { title: { M: 'changed', A: 'added', D: 'deleted' }[f.kind] }, f.kind),
        h('span.name', null, f.path.includes('/') ? h('span.dir', null, f.path.slice(0, f.path.lastIndexOf('/') + 1)) : null, f.path.slice(f.path.lastIndexOf('/') + 1)), h('span.count', null, h('span.p', null, `+${f.added}`), h('span.m', null, `−${f.removed}`)))));
    card.append(h('div.diff', null, list, body));
    show(files[0]);

    const foot = h('div.review-foot');
    if (r.applied) {
      foot.append(h('div.where', null, h('b', null, `Written to ${run.source.path}: `), r.applied.join(', '), run.patch ? h('div.path', null, `Patch: ${run.patch}`) : null),
        h('button.btn.small.ghost', { type: 'button', onclick: () => Sim.reveal('folder', run.id) }, icon('reveal'), 'Show in Finder'));
    } else if (s.refused) {
      // in the app, what bonsai found in the way; in the prototype, the one case it shows
      const why = typeof s.refused === 'object' ? [s.refused.message, ...(s.refused.problems.length ? [' ', s.refused.problems.join('; '), '.'] : [])]
        : [`${files[0].path} was changed on disk after the run began. Nothing was written: it is all of the changes or none.`];
      foot.append(h('div.where', { style: { color: 'var(--crit-ink)' } }, h('b', { style: { color: 'inherit' } }, 'Not written. '), why),
        LIVE ? h('button.btn.small.ghost', { type: 'button', onclick: () => Sim.reveal('run', run.id) }, icon('reveal'), 'Show the patch in Finder')
          : h('button.btn.small.ghost', { type: 'button' }, icon('down'), 'Save the patch…'),
        h('button.btn.small', { type: 'button', onclick: again }, 'Run it again'));
    } else {
      const write = (e) => {
        if (!LIVE) { r.applied = files.map((f) => `${{ M: 'changed', A: 'added', D: 'deleted' }[f.kind]} ${f.path}`); paintRun(mode, { top: true }); renderSidebar(); return; }
        e.currentTarget.disabled = true;
        Sim.apply(run.id, (applied, error, problems) => {
          if (applied) r.applied = applied; else s.refused = { message: error, problems: problems || [] };
          if (S[mode].id === run.id) paintRun(mode, { top: true });
          renderSidebar();
        });
      };
      foot.append(h('div.where', null, 'Write these changes to ', h('b', null, run.source.path), '? Every file is checked first: if one has changed on disk since the run began, nothing is written.'),
        h('button.btn.ghost', { type: 'button', title: run.patch ? `Kept as a patch: ${run.patch}` : 'The changes stay saved with the run.' }, 'Not now'),
        h('button.btn.primary', { type: 'button', onclick: write }, 'Write the changes'));
    }
    card.append(foot);
    return card;
  }

  // ------------------------------------------------------------------ the inspector

  function renderInspector() {
    const el = $('#inspector');
    el.dataset.open = String(S.inspector);
    if (!S.inspector) return;
    I = {};
    const body = h('div.insp-body.scroll');
    let title = 'What the model sees';
    if (S.mode === 'chat') {
      I.window = h('section.insp-sec');
      I.last = h('section.insp-sec');
      body.append(modelSection(), I.window, I.last, machineSection(), storeSection());
      paintWindow();
      paintLast();
    } else {
      const s = S[S.mode];
      const run = (s.live && s.live.run) || runsOf(S.mode).find((r) => r.id === s.id);
      title = run ? 'This run' : S.mode === 'ask' ? 'How a question is answered' : 'How a change is made';
      if (run) {
        I.limits = h('div.meters');
        body.append(h('section.insp-sec', null, h('h3', null, 'Limits'), I.limits), heatSection(run, s.live), machineSection(), boxSection());
        I.limits.replaceChildren(...limitRows(S.mode));
      } else {
        body.append(howSection(S.mode), boxSection(), machineSection());
      }
    }
    el.replaceChildren(h('div.insp-head', null, title), body);
  }

  function modelSection() {
    const st = S.chat.state, a = st.adapter;
    const input = h('input', { type: 'checkbox', checked: a.on, disabled: S.chat.generating || S.switching || other().on, 'aria-label': 'Trained adapter',
      onchange: (e) => switchAdapter(e.target.checked) });
    I.status = h('div.model-state', { role: 'status' });
    paintStatus();
    return h('section.insp-sec', null, h('h3', null, 'Model'),
      h('div.model-name', null, loadedModel().name), h('div.model-sub', null, loadedModel().detail), I.status,
      other().available ? h('div.adapter-row.other-row', null, h('span.l', { title: OTHER_HINT }, 'Abliterated model'), otherSwitch()) : null,
      a.available ? h('div.adapter-row', null, h('span.l', { title: 'What the model learned in training: working through long documents by writing code. In plain chat it may answer differently from the untrained model. Switching reloads the model, which takes a few seconds, and each reply is marked with the setting it was written under.' }, 'Trained adapter'),
        h('label.switch', null, input, h('span.track'))) : null);
  }
  function switchAdapter(on) {
    S.switching = true;
    S.chat.notice = { text: on ? 'Reloading the model with the trained adapter.' : 'Reloading the model without the adapter.', kind: 'info', icon: 'refresh' };
    paintDock();
    paintStatus();
    Sim.setAdapter(on, (state, error) => {
      S.switching = false;
      S.chat.state = state;
      S.chat.notice = error ? { text: error, kind: 'crit' } : null;
      paintDock();
      renderSidebar();
      renderInspector();
    });
  }

  // The window, block by block: the system prompt, then each message still in it, then the room left.
  function paintWindow() {
    if (!I.window) return;
    const st = S.chat.state, c = st.context, live = S.chat.live;
    const liveTokens = live && live.answer ? Math.round(live.answer.length / 3.6) + 12 : 0;      // the reasoning is never part of the window
    const total = c.window_tokens + liveTokens;
    const share = (tokens) => `${(tokens / c.window_high * 100).toFixed(3)}%`;
    const tip = h('div.tip', { hidden: true });
    const wrap = h('div.wmeter', { role: 'group', 'aria-label': `The model’s window: ${fmt(total)} of ${fmt(c.window_high)} tokens` });
    const bar = h('div.bar');
    const segs = [];
    const add = (cls, tokens, label, id) => {
      const seg = h('button.segm.' + cls, { type: 'button', tabIndex: segs.length ? -1 : 0, 'aria-label': `${label}, ${fmt(tokens)} tokens`, 'data-id': id, style: { width: share(tokens) } });
      const link = (on) => {
        const node = id && V.transcript ? V.transcript.querySelector(`.msg[data-id="${id}"]`) : null;
        if (node) node.classList.toggle('linked', on);
      };
      const showTip = () => {
        tip.replaceChildren(h('b', null, `${fmt(tokens)} tokens`), h('span', null, label));
        tip.hidden = false;
        tip.style.left = `${Math.min(Math.max(seg.offsetLeft + seg.offsetWidth / 2, 78), wrap.offsetWidth - 78)}px`;
        tip.style.top = `${wrap.offsetHeight + 2}px`;
        tip.classList.add('under');
        link(true);
      };
      const hideTip = () => { tip.hidden = true; link(false); };
      seg.addEventListener('pointerenter', showTip);
      seg.addEventListener('pointerleave', hideTip);
      seg.addEventListener('focus', showTip);
      seg.addEventListener('blur', hideTip);
      seg.addEventListener('click', () => { const node = id && V.transcript.querySelector(`.msg[data-id="${id}"]`); if (node) node.scrollIntoView({ block: 'center', behavior: 'smooth' }); });
      seg.addEventListener('keydown', (e) => {
        const at = segs.indexOf(seg);
        const to = e.key === 'ArrowRight' ? segs[at + 1] : e.key === 'ArrowLeft' ? segs[at - 1] : null;
        if (to) { e.preventDefault(); to.focus(); }
      });
      segs.push(seg);
      bar.append(seg);
    };
    add('system', c.system_tokens, 'The system prompt');
    const inWindow = st.messages.filter((m) => m.in_window);
    for (const m of inWindow) add(m.role, m.tokens, `${m.role === 'user' ? 'You' : 'bonsai'}, ${timeOf(m.created_at)}`, m.id);
    if (liveTokens) { add('live', liveTokens, 'The reply being written'); }
    bar.append(h('div.free'));
    wrap.append(bar, h('i.notch', { style: { left: share(c.window_low) }, title: `A trim brings the window back to about ${fmt(c.window_low)} tokens` }), tip);
    const messages = c.messages_total === 0 ? 'So far that is only the system prompt.'
      : c.messages_in_window === c.messages_total ? `All ${c.messages_total} messages of this conversation are in the window.`
        : `${c.messages_in_window} of ${c.messages_total} messages of this conversation are in the window.`;
    I.window.replaceChildren(
      h('h3', null, 'Window'),
      h('div.figure', null, fmt(total), h('small', null, `of ${fmt(c.window_high)} tokens`)),
      wrap,
      h('ul.legend', { 'aria-hidden': 'true' },
        h('li', null, h('i', { style: { background: 'var(--seg-system)' } }), 'System prompt'),
        h('li', null, h('i', { style: { background: 'var(--seg-you)' } }), 'You'),
        h('li', null, h('i', { style: { background: 'var(--seg-bonsai)' } }), 'bonsai')),
      h('p.note', null, messages),
      h('p.note', null, `Past ${fmt(c.window_high)} the oldest turns leave the window, back to about ${fmt(c.window_low)}, the mark on the bar. They stay stored. The model itself could hold ${fmt(c.model_limit)}.`),
      h('table.sr-only', null, h('caption', null, 'What is in the model’s window, in order'),
        h('tbody', null, h('tr', null, h('th', null, 'The system prompt'), h('td', null, `${c.system_tokens} tokens`)),
          inWindow.map((m) => h('tr', null, h('th', null, `${m.role === 'user' ? 'You' : 'bonsai'}, ${timeOf(m.created_at)}`), h('td', null, `${m.tokens} tokens`))))));
  }

  function tile(label, value, unit, state) {
    return h('div.tile', null, h('dt', null, label), h('dd', null, value, unit ? h('small', null, unit) : null, state || null));
  }
  function paintLast() {
    if (!I.last) return;
    const last = [...S.chat.state.messages].reverse().find((m) => m.stats);
    I.last.hidden = !last;
    if (!last) return;
    const s = last.stats, items = [];
    if (s.read_tokens !== undefined && s.read_tokens !== null) items.push(tile('Tokens read', fmt(s.read_tokens), s.prompt_tokens ? `of ${fmt(s.prompt_tokens)}` : 'new'));
    if (s.first_token_ms) items.push(tile('First token', (s.first_token_ms / 1000).toFixed(2), 's'));
    if (s.reply_tokens) items.push(tile('Reply length', fmt(s.reply_tokens), 'tokens'));
    if (s.reply_tokens && s.reply_ms) items.push(tile('Speed', String(Math.round(s.reply_tokens / (s.reply_ms / 1000))), 'tokens/s'));
    if (s.wall_ms) items.push(tile('Time', (s.wall_ms / 1000).toFixed(1), 's'));
    if (s.energy_j !== undefined && s.energy_j !== null) items.push(tile('Energy', fmt(s.energy_j), 'J'));
    I.last.replaceChildren(h('h3', null, 'Last reply'), h('dl.tiles', null, items));
  }
  function machineSection() {
    I.machine = h('dl.tiles');
    paintMachine();
    return h('section.insp-sec', null, h('h3', null, 'This Mac, now'), I.machine);
  }
  function paintMachine() {
    if (!I.machine) return;
    const m = Sim.live().machine;
    if (!m) {
      I.machine.replaceChildren(h('p.note', { style: { 'grid-column': '1 / -1' } }, 'Power, heat and fans are read by macmon, which is not installed. Without it there is also no temperature limit.'));
      return;
    }
    const hot = cfg.cooling.max_temp > 0 && m.cpu_temp > cfg.cooling.max_temp;
    I.machine.replaceChildren(...[
      has(m.system_watts) ? tile('Power', m.system_watts.toFixed(0), 'W') : null,
      has(m.cpu_temp) ? tile('CPU', m.cpu_temp.toFixed(0), '°C', hot ? h('span.state', null, icon('thermo'), `over ${cfg.cooling.max_temp} °C`) : null) : null,
      has(m.fan_rpm) ? tile('Fans', m.fan_rpm ? fmt(m.fan_rpm) : 'off', m.fan_rpm ? 'rpm' : '') : null,
      has(m.memory_pressure) ? tile('Memory pressure', String(Math.round(m.memory_pressure)), '%') : null].filter(Boolean));
  }
  function storeSection() {
    const st = S.chat.state.store;
    return h('section.insp-sec', null, h('h3', null, 'Stored history'),
      h('dl.tiles', null, tile('Messages', fmt(st.messages)), tile('Conversations', fmt(st.conversations))),
      h('p.path', { style: { 'margin-top': '10px' } }, st.path));
  }

  function limitRows(mode) {
    const s = S[mode], live = s.live;
    const run = (live && live.run) || runsOf(mode).find((r) => r.id === s.id);
    if (!run) return [];
    const limits = mode === 'ask' ? cfg.ask : cfg.code;
    const r = live ? live.result : run.result;
    const turns = live ? (r ? r.turns : live.turn) : r.turns;
    const seconds = live && !r ? live.seconds : r.seconds;
    const subs = live && !r ? live.subs : r.sub_calls;
    const seen = live ? live.turns : run.turns;
    const conversation = seen.reduce((n, t) => n + (t.read || 0), 0) + seen.reduce((n, t) => n + (t.tokens || 0), 0);
    const row = (name, value, of, shown, ofShown) => {
      const part = Math.min(1, value / of);
      return h('div.meter-row', null, h('div.head', null, h('span', null, name), h('b', null, shown, h('small', null, `of ${ofShown}`))),
        h('div.meter' + (part > 0.85 ? '.near' : ''), { role: 'meter', 'aria-label': name, 'aria-valuemin': '0', 'aria-valuemax': String(of), 'aria-valuenow': String(Math.round(value)), 'aria-valuetext': `${shown} of ${ofShown}` },
          h('i', { style: { width: `${(part * 100).toFixed(1)}%` } })));
    };
    return [
      row('Turns', turns, run.maxTurns, String(turns), String(run.maxTurns)),
      row('Time', seconds, limits.max_minutes * 60, mmss(seconds), mmss(limits.max_minutes * 60)),
      row('Sub-calls', subs, cfg.ask.sub_calls, String(subs), String(cfg.ask.sub_calls)),
      row('Its conversation, in tokens', conversation, cfg.ask.slot_tokens, fmt(conversation), fmt(cfg.ask.slot_tokens)),
    ];
  }

  // Heat over the run: one line on one axis, and the limit as a rule across it.
  function heatSection(run, live) {
    const turns = live ? live.turns : run.turns;
    const points = LIVE ? [] : [[0, 52]];      // the samples start from a Mac at rest; the app has what macmon read
    const machine = Sim.live().machine;
    let at = 0;
    for (const t of turns) { at += (t.seconds || 0) + (t.subs ? t.subs.seconds : 0); if (has(t.cpu)) points.push([at, t.cpu]); }
    if (live && live.running && live.seconds > at && machine && has(machine.cpu_temp)) points.push([live.seconds, Math.round(machine.cpu_temp)]);
    if (!points.length) {
      return h('section.insp-sec', null, h('h3', null, 'Heat during the run'),
        h('p.note', null, machine || !LIVE ? 'No temperature was kept with this run.' : 'The temperature is read by macmon, which is not installed.'));
    }
    if (points.length === 1) points.unshift([0, points[0][1]]);
    const whole = !live || !live.running ? ((live ? live.result : run.result) || {}).seconds || 0 : 0;
    const W = 264, H = 112, L = 26, Rt = 8, T = 8, B = 24;
    const maxX = Math.max(60, points[points.length - 1][0], whole);
    const x = (v) => L + (v / maxX) * (W - L - Rt), y = (v) => T + (1 - (v - 40) / 50) * (H - T - B);
    const d = points.map(([px, py], i) => `${i ? 'L' : 'M'}${x(px).toFixed(1)} ${y(py).toFixed(1)}`).join(' ');
    const lim = cfg.cooling.max_temp;
    const cross = svg('line', { class: 'cross', y1: T, y2: H - B, visibility: 'hidden' });
    const tip = h('div.tip', { hidden: true });
    const fig = h('div.heat');
    const end = points[points.length - 1];
    const chart = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `CPU temperature during the run, from ${points[0][1]} to ${end[1]} degrees; the limit is ${lim}` },
      [40, 60, 80].map((v) => [svg('line', { class: 'grid', x1: L, x2: W - Rt, y1: y(v), y2: y(v) }), svg('text', { class: 'axis', x: L - 6, y: y(v) + 3.5, 'text-anchor': 'end' }, `${v}°`)]),
      svg('line', { class: 'limit', x1: L, x2: W - Rt, y1: y(lim), y2: y(lim) }),
      svg('text', { class: 'limit-label', x: W - Rt, y: y(lim) - 4, 'text-anchor': 'end' }, `held above ${lim} °C`),
      svg('text', { class: 'axis', x: L, y: H - 4 }, '0:00'), svg('text', { class: 'axis', x: W - Rt, y: H - 4, 'text-anchor': 'end' }, mmss(maxX)),
      svg('path', { class: 'wash', d: `${d} L${x(end[0]).toFixed(1)} ${y(40)} L${x(0)} ${y(40)} Z` }),
      svg('path', { class: 'line', d }), cross,
      svg('circle', { class: 'end', cx: x(end[0]), cy: y(end[1]), r: 4 }),
      svg('rect', { class: 'hit', x: L, y: T, width: W - L - Rt, height: H - T - B }));
    chart.addEventListener('pointermove', (e) => {
      const box = chart.getBoundingClientRect();
      const at = ((e.clientX - box.left) / box.width * W - L) / (W - L - Rt) * maxX;
      const near = points.reduce((a, b) => (Math.abs(b[0] - at) < Math.abs(a[0] - at) ? b : a));
      cross.setAttribute('x1', x(near[0])); cross.setAttribute('x2', x(near[0])); cross.setAttribute('visibility', 'visible');
      tip.replaceChildren(h('b', null, `${near[1]} °C`), h('span', null, `at ${mmss(near[0])}`));
      tip.hidden = false;
      tip.style.left = `${Math.min(Math.max(x(near[0]) / W * box.width, 50), box.width - 50)}px`;
      tip.style.top = `${y(near[1]) / H * box.height - 8}px`;
    });
    chart.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; });
    fig.append(chart, tip, h('table.sr-only', null, h('caption', null, 'CPU temperature at the end of each turn'),
      h('tbody', null, points.map(([px, py]) => h('tr', null, h('th', null, mmss(px)), h('td', null, `${py} °C`))))));
    return h('section.insp-sec', null, h('h3', null, 'Heat during the run', h('span.aside', null, `now ${end[1]} °C`)), fig);
  }
  function boxSection() {
    const nobox = S[S.mode] && S[S.mode].nobox, box = DATA.box;
    const held = box.checks.filter((c) => c.ok).length;
    const good = (text) => h('div.turn-note', { style: { color: 'var(--accent-ink)' } }, icon('shield'), text);
    const bad = (text) => h('div.turn-note.warn', null, icon('alert'), text);
    const said = !LIVE ? (nobox ? bad('Docker is not running.') : good(`${box.checks.length} of ${box.checks.length} checks held`))
      : box.known === false ? h('div.turn-note', null, icon('info'), 'Asking Docker…')
        : !box.installed ? bad('Docker is not installed.') : !box.running ? bad('Docker is not running.') : !box.built ? bad('Its image is not built yet.')
          : !box.ready ? bad(box.why) : !box.checks.length ? good('Ready. It is tested before each run.')
            : held === box.checks.length ? good(`${held} of ${box.checks.length} checks held ${boxChecked()}`) : bad(`${box.checks.length - held} of ${box.checks.length} checks failed ${boxChecked()}`);
    return h('section.insp-sec', null, h('h3', null, 'The box'), said,
      h('p.note', { style: { 'margin-top': '8px' } }, 'A container started for one run and removed afterwards: no network, no folder of this Mac, 2 cores and 2 GiB.'),
      h('button.btn.small.ghost', { type: 'button', style: { 'margin-top': '10px' }, onclick: () => openLayer({ kind: 'box' }) }, 'See the checks'));
  }
  function howSection(mode) {
    const steps = mode === 'ask'
      ? ['The text goes into a Python session in the box, not into the prompt.', 'Each turn the model writes a block of code and sees what it printed.', 'Its code can hand a piece of the text to the model with a question of its own: a sub-call.', 'It stops when the code submits an answer, or at a limit.']
      : ['A copy of the project goes into the box, as files and as one text to search.', 'The model’s code reads and changes the copy and can run the tests there.', 'At the end the box says which files differ. You get that as a diff.', 'Nothing is written to your folder until you say so.'];
    return h('section.insp-sec', null, h('h3', null, 'In short'),
      h('ol', { style: { 'padding-left': '18px', 'list-style': 'decimal', display: 'grid', gap: '7px', 'font-size': '12.5px', color: 'var(--text2)' } }, steps.map((t) => h('li', null, t))),
      h('p.note', { style: { 'margin-top': '12px' } }, 'A run has its own model server, with one slot for the conversation and one for sub-calls. The chat’s model is unloaded while it runs.'));
  }

  // ------------------------------------------------------------------ sheets, dialogs and the model's popover

  function openLayer(layer) { S.layer = layer; renderLayer(); }
  function closeLayer() { S.layer = null; renderLayer(); }
  function toggleLayer(layer) { if (S.layer && S.layer.kind === layer.kind) closeLayer(); else openLayer(layer); }

  function renderLayer() {
    const win = $('#window');
    closeMenu();
    win.querySelectorAll(':scope > .layer, :scope > .popover, :scope > .dropzone').forEach((n) => n.remove());
    if (S.dropping) {
      const to = S.mode === 'code' && S.uses.code ? 'code' : S.uses.ask ? 'ask' : 'code';
      win.append(h('div.dropzone', null, icon('down'), h('b', null, to === 'code' ? 'Drop the project’s folder' : 'Drop to ask about it'),
        h('span', null, to === 'code' ? 'A copy goes into the box. Your files stay where they are.' : 'The file goes to the box, not into the model’s window.')));
    }
    if (S.layer && S.layer.kind === 'delete' && !findConversation(S.layer.id)) S.layer = null;      // it is gone already
    const L = S.layer;
    if (!L) return;
    if (L.kind === 'model') {
      const pop = modelPopover();
      win.append(pop);
      const away = (e) => {
        if (pop.contains(e.target) || e.target.closest('.model-btn')) return;
        document.removeEventListener('pointerdown', away, true);
        if (S.layer && S.layer.kind === 'model') closeLayer();
      };
      document.addEventListener('pointerdown', away, true);
      return;
    }
    const scrim = h('div.layer', { onclick: (e) => { if (e.target === scrim) closeLayer(); } });
    scrim.append(L.kind === 'settings' ? settingsSheet(L) : L.kind === 'box' ? boxSheet(L) : L.kind === 'keys' ? keysDialog() : L.kind === 'delete' ? deleteDialog(L) : eraseDialog());
    win.append(scrim);
    const first = scrim.querySelector('[data-first]');
    if (first) first.focus();
  }

  function modelPopover() {
    const a = S.chat.state.adapter;
    const busy = S.chat.generating || S.switching || !!liveRun(), idle = cfg.server.sleep_idle_seconds;
    const pop = h('div.popover', { role: 'dialog', 'aria-label': 'The model', style: { left: '8px', bottom: '50px' } },
      h('h3', null, 'The model'),
      h('div.model-name', null, loadedModel().name), h('div.model-sub', null, loadedModel().detail),
      other().available ? h('div.rowline', { style: { 'margin-top': '10px', 'box-shadow': 'inset 0 1px 0 var(--line)' } }, h('span', { title: OTHER_HINT }, 'Abliterated model'), otherSwitch(closeLayer)) : null,
      h('div.rowline', other().available ? null : { style: { 'margin-top': '10px', 'box-shadow': 'inset 0 1px 0 var(--line)' } }, h('span', null, 'Trained adapter'),
        h('label.switch', null, h('input', { type: 'checkbox', checked: a.on, disabled: busy || !a.available || other().on, 'aria-label': 'Trained adapter', onchange: (e) => { closeLayer(); switchAdapter(e.target.checked); } }), h('span.track'))),
      h('div.rowline', null, h('span', null, 'Unload it now', h('div.note', null, 'Frees about 7 GB. It reloads in about a second.')),
        h('button.btn.small', { type: 'button', disabled: busy || Sim.model !== 'ready',
          onclick: () => { Sim.unload((error) => { if (error) S.chat.notice = { text: error, kind: 'crit' }; closeLayer(); paintStatus(); if (V.dock) paintDock(); }); } }, 'Unload')),
      h('div.rowline', null, h('span.note', null, idle > 0 ? `Unloaded by itself after ${idle >= 120 ? `${Math.round(idle / 60)} minutes` : `${idle} seconds`} without a request.` : 'It stays loaded until you unload it or shut bonsai down.'),
        h('button.btn.small.ghost', { type: 'button', onclick: () => openLayer({ kind: 'settings', tab: 'model' }) }, 'Settings')),
      h('div.rowline', null, h('span', null, 'Shut bonsai down', h('div.note', null, LIVE && !OWN ? 'Closing this page does not stop it. This does, and unloads the model.' : 'Unloads the model and ends the app.')),
        h('button.btn.small', { type: 'button', onclick: shutDown }, icon('power'), 'Shut down')));
    return pop;
  }

  // The app is ended from the model's popover. The page stays, and says that bonsai has stopped.
  function shutDown() {
    S.layer = null;
    Sim.quit(() => { S.stopped = true; render(); if (OWN) Sim.own('stopped').catch(() => {}); });      // the app's own window ends with bonsai
  }

  const TABS = [['uses', 'Uses', 'passed'], ['model', 'Model', 'adapter'], ['window', 'Window', 'window'], ['cooling', 'Cooling', 'thermo'], ['runs', 'Assistant and Code', 'box'], ['history', 'History', 'db'], ['look', 'Appearance', 'sun'], ['about', 'About', 'info']];
  function settingsSheet(L) {
    // What is typed or switched is written to the config file at once (bonsai/config.py::change checks it
    // first). If it cannot be, the line under the page says why and the field goes back to what holds.
    const said = h('p.sheet-note', { role: 'status' });
    const tell = (error, fine) => { said.textContent = error || fine || ''; said.classList.toggle('fine', !error); };
    const set = (section, key, value, back, fine) => Sim.set(section, key, value, (error) => { tell(error, fine); if (error && back) back(); });
    // `at` names the setting: [section, key], and for a number shown in other units how many of the file's make one of them
    const number = (value, unit, at, fine) => {
      const input = h('input.numfield', { type: 'text', inputmode: 'decimal', value: String(value), 'aria-label': unit });
      if (at) {
        let held = String(value);
        input.addEventListener('change', () => {
          const typed = Number(input.value.trim().replace(',', '.'));
          if (input.value.trim() === '' || Number.isNaN(typed)) { input.value = held; return; }
          const asked = String(typed), before = held;
          const value = at[2] ? typed * at[2] : typed;
          set(at[0], at[1], at[1] === 'sleep_idle_seconds' && value <= 0 ? -1 : value, () => { held = before; input.value = before; }, fine);
          held = asked;
          input.value = asked;
        });
        input.addEventListener('keydown', (e) => { if (e.key === 'Enter') input.blur(); });
      }
      return h('span.v', null, input, h('span.unit', null, unit));
    };
    const row = (label, help, control) => h('div.setting', null, h('div.l', null, h('b', null, label), help ? h('span', null, help) : null), control || null);
    const toggle = (on, label, at, then) => {
      const input = h('input', { type: 'checkbox', checked: on, 'aria-label': label });
      if (at) input.addEventListener('change', () => { set(at[0], at[1], input.checked, () => { input.checked = !input.checked; }); if (then) then(input.checked); });
      return h('label.switch', null, input, h('span.track'));
    };
    const b = cfg.budget, c = cfg.cooling, look = cfg.look || { numbers: true, margin: true };
    const adapter = S.chat.state.adapter;
    const useSwitch = (m) => {
      const only = S.uses[m.id] && inUse().length === 1;
      return h('label.switch', { title: only ? 'One use at least stays on.' : '' }, h('input', { type: 'checkbox', checked: S.uses[m.id], disabled: only, 'aria-label': m.use,
        onchange: (e) => { S.uses[m.id] = e.target.checked; if (!S.uses[S.mode]) S.mode = inUse()[0].id; if (LIVE) Sim.set('app', 'uses', inUse().map((x) => x.id), () => {}); render(); } }), h('span.track'));
    };
    const idle = cfg.server.sleep_idle_seconds;
    const reading = cfg.reading || { keep: 'ask', files: 0, bytes: 0, path: '' };
    const sizeOf = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : bytes >= 1e6 ? `${Math.round(bytes / 1e6)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`);
    const pages = {
      uses: () => [
        h('p.note', { style: { padding: '14px 0 4px' } }, 'What bonsai is for on this Mac. A use that is off is left out of the sidebar. Nothing it stored is removed, and it can be switched on again here.'),
        MODES.map((m) => row(m.use, [m.what, m.docker ? dockerNeed() : null], useSwitch(m))),
        h('p.note', { style: { 'padding-top': '12px' } }, 'One at least stays on.'),
      ],
      model: () => [
        row('Model file', `${cfg.model.path}. bonsai works with this one model: its adapter was trained for it.`, h('button.btn.small.ghost', { type: 'button', onclick: () => Sim.reveal('model') }, icon('reveal'), 'Show in Finder')),
        other().available ? row('Abliterated model', `${other().file}. ${OTHER_HINT}`, otherSwitch(closeLayer)) : null,
        !LIVE || adapter.available
          ? row('Trained adapter', `${cfg.model.adapter} · ${cfg.model.adapterSize}. Loaded on top of the same model file. Each reply is marked with the setting it was written under.`,
              h('label.switch', null, h('input', { type: 'checkbox', checked: Sim.adapterOn, disabled: S.chat.generating || S.switching || !!liveRun() || other().on, 'aria-label': 'Trained adapter',
                onchange: (e) => { closeLayer(); switchAdapter(e.target.checked); } }), h('span.track')))
          : row('Trained adapter', 'There is no adapter file on this Mac, so the model runs as it was downloaded.', null),
        row('Unload the model when idle', 'Frees about 7 GB. The next message reloads it in about a second and reads the window again, unless what it has read is kept (the next line).' + (LIVE ? ' 0 means never.' : ''),
          number(idle > 0 ? idle / 60 : 0, 'minutes', ['server', 'sleep_idle_seconds', 60], 'Saved. It holds from the next time the model is loaded.')),
        row('Keep what the model has read', [`Written to disk when a conversation has been quiet for two minutes and before the model is unloaded, and taken back with your next message, so the conversation is not read again. ${reading.files ? `${plural(reading.files, 'conversation')}, ${sizeOf(reading.bytes)}` : 'Nothing is kept yet'}, in ${reading.path}. Deleting a conversation removes its file; switching this off removes them all.`,
          reading.keep === 'ask' ? ' Not decided yet: the chat asks after the first reply that had to wait.' : null],
          (() => {
            const input = h('input', { type: 'checkbox', checked: reading.keep === 'on', 'aria-label': 'Keep what the model has read' });
            input.addEventListener('change', () => { const keep = input.checked ? 'on' : 'off'; set('chat', 'keep_reading', keep, () => { input.checked = !input.checked; }); if (S.chat.notice && S.chat.notice.offer) { S.chat.notice = null; if (V.notice) paintNotice(); } });
            return h('label.switch', null, input, h('span.track'));
          })()),
        row('Room the model server keeps', 'The most the model could hold in one call. The window below stays well under it.', h('span.v', null, fmt(cfg.server.context), h('span.unit', null, 'tokens'))),
      ],
      window: () => [
        h('div.group-title', null, 'What the model reads each turn'),
        row('Trim the window above', 'Past this, the oldest exchanges leave the window in one step.', number(b.window_high, 'tokens', ['budget', 'window_high'])),
        row('Trim it down to', 'Dropped turns stay in the store. A smaller window reads faster and keeps the Mac cooler.', number(b.window_low, 'tokens', ['budget', 'window_low'])),
        h('div.group-title', null, 'How long a reply may be'),
        row('A reply', null, number(b.reply_max, 'tokens', ['budget', 'reply_max'])),
        row('With Think first', 'The reasoning counts towards it.', number(b.think_max, 'tokens', ['budget', 'think_max'])),
        row('A long reply', 'Enough for a whole small program. Written in bursts with rests.', number(b.long_max, 'tokens', ['budget', 'long_max'])),
      ],
      cooling: () => [
        row('Hold the model still above', 'The hotter of the CPU and the GPU. It goes on once the Mac is 5 °C under this.', number(c.max_temp, '°C', ['cooling', 'max_temp'])),
        row('…or when the fans pass', null, number(c.max_fan_rpm, 'rpm', ['cooling', 'max_fan_rpm'])),
        row('The longest one hold lasts', 'After that the model gets a short turn again.', number(c.max_hold_seconds, 'seconds', ['cooling', 'max_hold_seconds'])),
        h('div.group-title', null, 'Long work: long replies, Ask and Code'),
        row('Work in bursts of', null, number(Number(c.burst_seconds).toFixed(1), 'seconds', ['cooling', 'burst_seconds'])),
        row('Rest for each second worked', 'With 2, the model is busy a third of the time. 0 switches the rests off.', number(Number(c.rest).toFixed(1), 'seconds', ['cooling', 'rest'])),
        h('p.note', { style: { 'padding-top': '12px' } }, 'The temperature comes from macmon. Without it there are no readings and no limit.'),
      ],
      runs: () => [
        h('div.group-title', null, 'A question about a file or folder'),
        row('Turns at most', null, number(cfg.ask.max_turns, 'turns', ['ask', 'max_turns'])),
        row('Time at most', 'Out of turns or out of time with no answer, the model is asked once for the best one it has.', number(cfg.ask.max_minutes, 'minutes', ['ask', 'max_minutes'])),
        !LIVE || adapter.available ? row('Start with the trained adapter', 'On unless you switch it off. On your own files the plain model has been right more often so far.', toggle(LIVE ? !!cfg.ask.adapter : true, 'Start questions with the trained adapter', ['app', 'ask_adapter'])) : null,
        h('div.group-title', null, 'A change to a project'),
        row('Turns at most', null, number(cfg.code.max_turns, 'turns', ['code', 'max_turns'])),
        row('Time at most', null, number(cfg.code.max_minutes, 'minutes', ['code', 'max_minutes'])),
        row('Tests are run with', 'Inside the box. Empty means pytest, which runs unittest tests as well.', (() => {
          const input = h('input.numfield.mono', { type: 'text', style: { width: '190px', 'text-align': 'left' }, placeholder: 'pytest', value: cfg.code.test_command, 'aria-label': 'Test command', spellcheck: false });
          let held = cfg.code.test_command;
          input.addEventListener('change', () => { const asked = input.value.trim(), before = held; set('code', 'test_command', asked, () => { held = before; input.value = before; }); held = asked; });
          input.addEventListener('keydown', (e) => { if (e.key === 'Enter') input.blur(); });
          return input;
        })()),
      ],
      history: () => [
        row('Stored on this Mac', `${fmt(cfg.store.messages)} messages in ${fmt(cfg.store.conversations)} conversations, word for word, in one SQLite file.`, h('button.btn.small.ghost', { type: 'button', onclick: () => Sim.reveal('db') }, icon('reveal'), 'Show in Finder')),
        row('Where', cfg.store.path, null),
        row('Erase all history', 'Deletes every conversation and rewrites the file, so the text is gone from the disk as well.', h('button.btn.small.danger', { type: 'button', disabled: S.chat.generating || !!liveRun(), onclick: () => openLayer({ kind: 'erase' }) }, 'Erase…')),
      ],
      look: () => [
        row('Theme', null, h('span.seg', { role: 'group', 'aria-label': 'Theme' }, [['system', 'As the Mac'], ['light', 'Light'], ['dark', 'Dark']].map(([value, text]) =>
          h('button', { type: 'button', 'aria-pressed': String(S.theme === value), onclick: () => { setTheme(value); renderLayer(); } }, text)))),
        row('Numbers under each reply', 'Tokens read, the time to the first token, the speed and the energy.', toggle(look.numbers, 'Numbers under each reply', ['chat', 'show_stats'], (on) => { look.numbers = on; if (V.transcript) paintTranscript(); })),
        row('The margin line', 'Marks in the transcript which messages the model still sees.', toggle(look.margin, 'The margin line', ['app', 'margin_line'], (on) => { look.margin = on; if (V.transcript) paintTranscript(); })),
      ],
      about: () => [
        h('div.about', null, (() => { const i = Bits.icon(); i.setAttribute('class', 'appicon'); return i; })(),
          h('div', null, (() => { const w = wordmark(); w.style.setProperty('--px', '4px'); return w; })(),
            h('p.note', null, `Version ${cfg.version}. A local assistant for the computer you already have.`))),
        row('Settings file', LIVE ? `${cfg.files.config}. Everything on these pages is kept there, with more that is not shown here.` : '~/Library/Application Support/pocket-rlm/config.toml', h('button.btn.small.ghost', { type: 'button', onclick: () => Sim.reveal('config') }, 'Open')),
        row('Where the idea comes from', 'The paper “Language Model Harnesses Can Be Compositional Generalizers”. The loop is that paper’s, in plain Python.', null),
        row('Keyboard', null, h('button.btn.small.ghost', { type: 'button', onclick: () => openLayer({ kind: 'keys' }) }, 'Show the keys')),
      ],
    };
    const tab = TABS.find((t) => t[0] === L.tab) || TABS[0];
    return h('div.sheet', { role: 'dialog', 'aria-label': 'Settings' },
      h('nav.sheet-nav', null, h('h2', null, 'Settings'), TABS.map(([id, name, ic]) =>
        h('button', { type: 'button', 'aria-current': String(id === tab[0]), onclick: () => openLayer({ kind: 'settings', tab: id }) }, icon(ic), name))),
      h('div.sheet-main', null,
        h('div.sheet-head', null, h('h2', null, tab[1]), h('button.iconbtn', { type: 'button', 'aria-label': 'Close', 'data-first': '', onclick: closeLayer }, icon('x'))),
        h('div.sheet-body.scroll', null, pages[tab[0]](), LIVE ? said : null)));
  }

  // The box's sheet in the app: what Docker says, what the box's own test found when it last ran, and
  // the test itself, whose checks come in one at a time.
  function boxSheetHere(L) {
    const box = DATA.box, testing = L.running !== undefined;
    const checks = testing ? L.found : box.checks;
    const held = checks.filter((c) => c.ok).length, failed = checks.length - held;
    const big = testing ? `${held} held so far` : checks.length ? `${held} of ${checks.length} held`
      : box.known === false ? 'Asking Docker…' : box.ready ? 'Ready' : !box.installed ? 'Docker is not installed' : !box.running ? 'Docker is not running' : !box.built ? 'Not built yet' : 'Cannot be used';
    const small = testing ? 'trying to break out…' : checks.length ? `checked ${boxChecked()}, in ${box.seconds} s`
      : box.ready ? 'not tested from this window yet; it is tested before every run' : '';
    const hero = h('div.box-hero' + (failed || (!testing && !checks.length && box.known !== false && !box.ready) ? '.failed' : ''), null, h('span.badge', null, icon(failed ? 'alert' : 'shield')),
      h('div', null, h('div.big', null, big, small ? h('small', null, small) : null),
        h('p.note', null, [box.docker, box.image].filter(Boolean).join(' · '))));
    const after = (error) => {
      if (!S.layer || S.layer.kind !== 'box') return;
      S.layer = { kind: 'box', error: error || null };
      renderLayer();
      renderInspector();
      if (S.mode !== 'chat' && !S[S.mode].id && !S[S.mode].live) mountForm(S.mode);
    };
    const recheck = () => {
      S.layer = { kind: 'box', running: 0, found: [] };
      renderLayer();
      Sim.boxCheck((i, check) => { if (S.layer && S.layer.kind === 'box' && S.layer.found) { S.layer.found.push(check); S.layer.running = i + 1; renderLayer(); } }, after);
    };
    return h('div.sheet', { role: 'dialog', 'aria-label': 'The box', style: { width: 'min(660px, 100%)', height: 'min(620px, 100%)' } },
      h('div.sheet-main', null,
        h('div.sheet-head', null, h('h2', null, 'The box: where the model’s code runs'),
          h('button.btn.small', { type: 'button', disabled: testing || !box.ready || !!liveRun(), title: liveRun() ? 'A run is using the box.' : 'Start a box and try to break out of it. About ten seconds.', onclick: recheck }, icon('refresh'), checks.length ? 'Check again' : 'Check it now'),
          h('button.iconbtn', { type: 'button', 'aria-label': 'Close', 'data-first': '', onclick: closeLayer }, icon('x'))),
        h('div.sheet-body.scroll', null, hero,
          L.error ? h('div.callout.crit', { style: { 'margin-bottom': '12px' } }, icon('alert'), h('div', null, h('b', null, 'The test could not run. '), L.error)) : null,
          failed ? h('div.callout.crit', { style: { 'margin-bottom': '12px' } }, icon('alert'), h('div', null, h('b', null, 'A check failed. '), 'Model-written code will not be run until all of them hold. Chat is not affected.')) : null,
          !testing && !box.ready && box.known !== false ? h('div', { style: { 'margin-bottom': '12px' } }, boxCallout(S.mode === 'code' ? 'code' : 'ask')) : null,
          h('div.given', null, box.given.map((g) => h('span.chip', null, g))),
          !testing && !failed && box.home_reachable ? h('div.callout.warn', { style: { 'margin-bottom': '6px' } }, icon('info'), h('div', null, h('b', null, 'One thing outside the box. '),
            `Docker Desktop makes these folders of this Mac available to its own Linux machine: ${box.shared.join(', ')}. The box is given none of them. They matter only if a program ever broke out of the box. To close that, remove them under Docker Desktop > Settings > Resources > File sharing.`)) : null,
          h('div.checks', null, checks.map((c) => h('div.check' + (c.ok ? '' : '.failed'), null, icon(c.ok ? 'passed' : 'failed'),
            h('b', null, c.name, h('small', null, c.ok ? 'held' : 'FAILED')), h('p', null, c.detail)))))));
  }

  function boxSheet(L) {
    if (LIVE) return boxSheetHere(L);
    const all = DATA.box.checks;
    const checks = all.map((c, i) => ({ ...c, ok: !(L.failed && i === 5), detail: L.failed && i === 5 ? 'found /Users and a test file under it; shared folders mounted: /Users' : c.detail }));
    const shown = L.running !== undefined ? checks.slice(0, L.running) : checks;
    const held = shown.filter((c) => c.ok).length;
    const failed = shown.length - held;
    const hero = h('div.box-hero' + (failed ? '.failed' : ''), null, h('span.badge', null, icon(failed ? 'alert' : 'shield')),
      h('div', null, h('div.big', null, L.running !== undefined ? `${held} of ${all.length}` : `${held} of ${shown.length} held`,
        h('small', null, L.running !== undefined ? 'trying to break out…' : `checked ${DATA.box.checked}, in ${DATA.box.seconds} s`)),
        h('p.note', null, `${DATA.box.docker} · ${DATA.box.image}`)));
    const recheck = () => {
      S.layer = { kind: 'box', running: 0 };
      renderLayer();
      Sim.boxCheck((i) => { if (S.layer && S.layer.kind === 'box') { S.layer.running = i + 1; renderLayer(); } },
        () => { if (S.layer && S.layer.kind === 'box') { DATA.box.checked = 'just now'; S.layer = { kind: 'box' }; renderLayer(); render(); } });
    };
    return h('div.sheet', { role: 'dialog', 'aria-label': 'The box', style: { width: 'min(660px, 100%)', height: 'min(620px, 100%)' } },
      h('div.sheet-main', null,
        h('div.sheet-head', null, h('h2', null, 'The box: where the model’s code runs'),
          h('button.btn.small', { type: 'button', disabled: L.running !== undefined, onclick: recheck }, icon('refresh'), 'Check again'),
          h('button.iconbtn', { type: 'button', 'aria-label': 'Close', 'data-first': '', onclick: closeLayer }, icon('x'))),
        h('div.sheet-body.scroll', null, hero,
          failed ? h('div.callout.crit', { style: { 'margin-bottom': '12px' } }, icon('alert'), h('div', null, h('b', null, 'A check failed. '), 'Model-written code will not be run until all of them hold. Chat is not affected.')) : null,
          h('div.given', null, DATA.box.given.map((g) => h('span.chip', null, g))),
          L.running === undefined && !failed ? h('div.callout.warn', { style: { 'margin-bottom': '6px' } }, icon('info'), h('div', null, h('b', null, 'One thing outside the box. '),
            `Docker Desktop makes these folders of this Mac available to its own Linux machine: ${DATA.box.shared.join(', ')}. The box is given none of them. They matter only if a program ever broke out of the box. To close that, remove them under Docker Desktop > Settings > Resources > File sharing.`)) : null,
          h('div.checks', null, shown.map((c) => h('div.check' + (c.ok ? '' : '.failed'), null, icon(c.ok ? 'passed' : 'failed'),
            h('b', null, c.name, h('small', null, c.ok ? 'held' : 'FAILED')), h('p', null, c.detail)))))));
  }

  function keysDialog() {
    const keys = [['New conversation, question or task', '⌘N'], ['Search every message', '⌘K'], ['Chat, Assistant, Code', '⌘1  ⌘2  ⌘3'], ['Show or hide the details', '⌥⌘I'], ['Show or hide the sidebar', '⌃⌘S'],
      ['Stop a reply or a run', '⌘.'], ['Send', '↩'], ['A new line in a message', '⇧↩'], ['Ask, or start a task', '⌘↩'], ['Settings', '⌘,'], ['The box', '⇧⌘B']]
      // in a browser's tab, ⌘N, ⌘1 to ⌘3 and ⌘, are the browser's own and never reach the page
      .filter(([, key]) => !LIVE || OWN || !/⌘N|⌘1|⌘,/.test(key));
    return h('div.dialog', { role: 'dialog', 'aria-label': 'Keyboard', style: { width: 'min(460px, 100%)' } }, h('h2', null, 'Keyboard'),
      h('div.keys', { style: { 'margin-top': '10px' } }, keys.map(([what, key]) => [h('span', null, what), h('kbd', null, key)])),
      h('div.acts', null, h('button.btn.primary', { type: 'button', 'data-first': '', onclick: closeLayer }, 'Done')));
  }
  function eraseDialog() {
    const erase = () => {
      Sim.erase((state, error) => {
        S.chat.state = state;
        S.chat.notice = error ? { text: error, kind: 'crit' } : null;
        S.layer = null;
        if (S.uses.chat) S.mode = 'chat';
        render();
      });
    };
    return h('div.dialog', { role: 'alertdialog', 'aria-label': 'Erase all history' },
      h('h2', null, 'Erase every stored conversation?'),
      h('p', null, `${fmt(cfg.store.messages)} messages in ${fmt(cfg.store.conversations)} conversations will be deleted, and the file rewritten so that the text is gone from the disk too. Saved runs of Ask and Code are not touched.`),
      h('p', { style: { color: 'var(--crit-ink)' } }, 'This cannot be undone.'),
      h('div.acts', null, h('button.btn', { type: 'button', 'data-first': '', onclick: closeLayer }, 'Cancel'), h('button.btn.danger', { type: 'button', onclick: erase }, 'Erase everything')));
  }

  // One conversation is deleted, from the menu on it in the list. It is asked first, and one that is in the list
  // can be moved to the archive instead: it is kept there, and can be brought back.
  function deleteDialog(L) {
    const c = findConversation(L.id);
    const open = c.id === S.chat.state.conversation_id;
    const count = open ? S.chat.state.messages.length : c.messages ? c.messages.length : c.count;
    const title = c.title || 'New conversation';
    const once = (act) => () => { if (L.going) return; L.going = true; act(); };
    return h('div.dialog', { role: 'alertdialog', 'aria-label': 'Delete this conversation' },
      h('h2', null, 'Delete this conversation?'),
      h('p', null, `“${title.length > 90 ? title.slice(0, 90).trimEnd() + '…' : title}”${has(count) ? ` and its ${plural(count, 'message')}` : ''} will be deleted, and the file rewritten so that the text is gone from the disk too.`),
      h('p', { style: { color: 'var(--crit-ink)' } }, 'This cannot be undone.'),
      c.archived ? null : h('p', null, 'If it might be useful later, move it to the archive instead. It leaves the list but stays stored, a search still finds it, and it can be moved back.'),
      h('div.acts', null, h('button.btn', { type: 'button', 'data-first': '', onclick: closeLayer }, 'Cancel'),
        c.archived ? null : h('button.btn', { type: 'button', onclick: once(() => setArchived(c, true)) }, icon('archive'), 'Move to archive'),
        h('button.btn.danger', { type: 'button', onclick: once(() => Sim.eraseOne(c.id, afterMoved(open))) }, 'Delete for good')));
  }

  // ------------------------------------------------------------------ before the app: first start, loading

  // The tree and the name side by side, as on the landing page.
  function lockup(busy) {
    const bits = h('pre.bits');
    tree = Bits.draw(bits, { still: Sim.STILL, busy });
    return h('div.lockup', null, bits, wordmark());
  }

  function renderBoot() {
    const win = $('#window');
    win.querySelectorAll(':scope > .boot').forEach((n) => n.remove());
    if (!S.boot && !S.stopped) return;
    if (tree) { tree.stop(); tree = null; }
    const boot = h('div.boot');
    const problem = LIVE && S.boot === 'loading' ? Sim.live().problem : null;
    if (S.stopped) {
      boot.append(lights(), lockup(false), h('h2', null, 'bonsai has stopped'),
        h('p.sub', null, LIVE ? 'The model is unloaded. To start bonsai again, run bin/bonsai in Terminal. You can close this page.' : 'The model is unloaded, and the app has ended.'));
    } else if (problem) {
      // the model was there, and still it did not load: what the model server said, and another try
      boot.append(lights(), lockup(false), h('h2', null, 'The model could not be loaded'), h('p.sub.problem', null, problem),
        h('div.start', null, h('button.btn.primary', { type: 'button', onclick: () => Sim.load(() => { renderBoot(); paintStatus(); }) }, 'Try again')));
    } else if (S.boot === 'loading') {
      boot.append(lights(), lockup(true), h('h2', null, 'Loading the model'),
        h('p.sub', null, `${cfg.model.name}, ${cfg.model.detail.split(' · ')[1]} into memory. About a second when it was used recently.`), ticker());
      // the prototype has no model to wait for; the app goes on when the model says it is there (see startLive)
      if (!LIVE && !Sim.STILL) setTimeout(() => { if (S.boot === 'loading') { S.boot = null; render(); } }, 5200);
    } else if (S.boot === 'uses') bootUses(boot);
    else if (LIVE) bootNeedsHere(boot);
    else bootNeeds(boot);
    win.append(boot);
  }

  // The first page in the app itself: what this Mac has is ticked, and what it lacks says how to get it.
  function bootNeedsHere(boot) {
    const needs = DATA.needs;
    const need = (ok, ic, title, text, control) => h('div.need' + (ok ? '.done' : ''), null, h('span.badge', null, icon(ok ? 'check' : ic)),
      h('div.l', null, h('b', null, title), text), control || null);
    const copied = h('span', null, 'Copy');
    const ready = needs.model && needs.engine;
    boot.append(lights(), lockup(false),
      h('h2', null, 'Requirements'),
      h('p.sub', null, 'bonsai needs an AI model and an engine to run it. Both stay on this Mac.'),
      h('div.needs', null,
        needs.model
          ? need(true, 'down', 'The model', h('span', null, `${cfg.model.name}, ${cfg.model.detail.split(' · ').slice(0, 2).join(', ')}. On this Mac.`))
          : need(false, 'down', 'The model', [h('span', null, `${cfg.model.file} is not on this Mac yet. bonsai looks for it here:`), h('span.path', null, needs.model_path)]),
        needs.engine
          ? need(true, 'bolt', 'The inference engine', h('span', null, 'Runs the model (llama.cpp).'))
          : need(false, 'bolt', 'The inference engine', h('span', null, 'llama.cpp is not installed. In Terminal: ', h('code', null, 'brew install llama.cpp')),
              h('button.btn.small', { type: 'button', onclick: () => { copyText('brew install llama.cpp'); copied.textContent = 'Copied'; setTimeout(() => { copied.textContent = 'Copy'; }, 1400); } }, icon('copy'), copied))),
      h('div.start', null,
        ready ? h('button.btn.primary', { type: 'button', onclick: () => { S.boot = DATA.first ? 'uses' : 'loading'; Sim.load(() => {}); render(); } }, 'Continue')
          : h('button.btn.primary', { type: 'button', onclick: () => location.reload() }, 'Check again'),
        h('p.note', null, ready ? 'From here on nothing leaves this Mac.' : 'When both are there, check again.')));
  }

  // The first page: the two things bonsai runs on. Its own parts, the harness and the adapter, come with the app.
  // The tree is drawn once: what changes while the model comes down is painted under it, in place.
  function bootNeeds(boot) {
    const F = S.first || (S.first = { got: 2.1, total: 6.2, state: Sim.STILL ? 'going' : 'ask' });
    const needs = h('div.needs'), start = h('div.start');
    const need = (ok, ic, title, text, control) => h('div.need' + (ok ? '.done' : ''), null, h('span.badge', null, icon(ok ? 'check' : ic)),
      h('div.l', null, h('b', null, title), text), control || null);
    const left = (got) => { const t = (F.total - got) / 0.038; return t > 75 ? `about ${Math.round(t / 60)} min left` : t > 4 ? 'under a minute left' : 'checking the file'; };
    const download = () => {
      F.state = 'going';
      paint();
      Sim.download((got) => { F.got = got; const n = $('#dl-text'), b = $('#dl-bar'); if (n) n.textContent = `${got.toFixed(1)} of ${F.total} GB · ${left(got)}`; if (b) b.style.width = `${got / F.total * 100}%`; },
        () => { F.state = 'done'; if (needs.isConnected) paint(); });
    };
    const paint = () => {
      const done = F.state === 'done';
      const model = done ? need(true, 'down', 'The model', h('span', null, `${cfg.model.name}, ${cfg.model.detail.split(' · ').slice(0, 2).join(', ')}. On this Mac.`))
        : F.state === 'going' ? need(false, 'down', 'The model', [h('span', { id: 'dl-text' }, `${F.got.toFixed(1)} of ${F.total} GB · ${left(F.got)}`), h('div.bar', null, h('i', { id: 'dl-bar', style: { width: `${F.got / F.total * 100}%` } }))])
          : need(false, 'down', 'The model', h('span', null, `${cfg.model.name}, 4-bit: a download of ${F.total} GB.`),
              h('button.btn.small.primary', { type: 'button', onclick: download }, 'Download'));
      needs.replaceChildren(model, need(true, 'bolt', 'The inference engine', h('span', null, 'Runs the model (llama.cpp).')));
      start.replaceChildren(
        h('button.btn.primary', { type: 'button', disabled: !done, onclick: () => { S.uses = { chat: true, ask: false, code: false }; S.boot = 'uses'; renderBoot(); } }, 'Continue'),
        // the line is there from the start, empty, so that nothing on the page moves when it gets its words
        h('p.note', null, done ? 'From here on nothing leaves this Mac.' : ' '));
    };
    paint();
    boot.append(lights(), lockup(false),
      h('h2', null, 'Requirements'),
      h('p.sub', null, 'bonsai needs an AI model and an engine to run it. Both stay on this Mac.'),
      needs, start);
  }

  // The second page: what bonsai will be used for. One or more of the three; Settings changes it later.
  function bootUses(boot) {
    const U = S.uses;
    const start = h('button.btn.primary', { type: 'button', onclick: () => {
      S.first = null;
      S.mode = inUse()[0].id;
      if (LIVE) { Sim.set('app', 'uses', inUse().map((m) => m.id), () => {}); S.boot = Sim.model === 'loading' ? 'loading' : null; }
      else S.boot = 'loading';
      render();
    } }, 'Start');
    const note = h('p.note');
    const cards = MODES.map((m) => {
      const tick = h('span.tick', { 'aria-hidden': 'true' });
      const card = h('label.use', null,
        h('input', { type: 'checkbox', checked: U[m.id], onchange: (e) => { U[m.id] = e.target.checked; sync(); } }),
        h('span.badge', null, icon(m.icon)),
        h('span.l', null, h('b', null, m.use), h('span', null, m.what), m.docker ? dockerNeed() : h('span.req.ok', null, icon('check'), 'Needs nothing more.')),
        tick);
      return { m, card, tick };
    });
    const sync = () => {
      for (const { m, card, tick } of cards) { card.classList.toggle('on', U[m.id]); tick.replaceChildren(...(U[m.id] ? [icon('check')] : [])); }
      const chosen = inUse();
      start.disabled = !chosen.length;
      note.textContent = !chosen.length ? 'Choose at least one.'
        : !hasDocker() && chosen.some((m) => m.docker) ? 'You can start now and set Docker up later: a use that needs it says so when you open it.'
          : 'You can change this later in Settings.';
    };
    sync();
    boot.append(h('div.top', null, lights(), wordmark()),
      h('h2.big', null, 'What will you use bonsai for?'),
      h('p.sub', null, 'Choose one or more.'),
      h('div.uses', { role: 'group', 'aria-label': 'What you will use bonsai for' }, cards.map((c) => c.card)),
      h('div.start', null, h('div.pair', null,
        h('button.btn.ghost', { type: 'button', onclick: () => { S.boot = 'first'; renderBoot(); } }, 'Back'), start), note));
  }

  // ------------------------------------------------------------------ the whole window, and the clock

  function render() {
    for (const t of tickers) t.stop();
    tickers.clear();
    V = {};
    renderSidebar();
    if (S.mode === 'chat') mountChat();
    else if (S[S.mode].id || S[S.mode].live) mountRun(S.mode);
    else mountForm(S.mode);
    renderInspector();
    renderLayer();
    renderBoot();
    renderReview();
  }

  if (!Sim.STILL) {
    setInterval(() => {
      paintStatus();
      paintMachine();
    }, 1000);
  }

  function setTheme(theme) {
    S.theme = theme;
    document.documentElement.dataset.theme = theme;
    if (LIVE) Sim.set('app', 'theme', theme, () => {});
    renderReview();
  }
  const SIZES = { compact: [960, 640, 'Compact'], default: [1240, 800, 'Default'], wide: [1480, 900, 'Wide'] };
  function setSize(size) {
    S.size = size;
    const win = $('#window');
    win.style.setProperty('--w', SIZES[size][0] + 'px');
    win.style.setProperty('--h', SIZES[size][1] + 'px');
    renderReview();
  }

  // A narrow window starts without the details, and a narrower one without the sidebar as well. Their
  // buttons in the toolbar bring each back, laid over the text.
  const fits = { details: null, sidebar: null };
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width;
    const details = width >= 1060, sidebar = width >= 800;
    if (details !== fits.details) {
      fits.details = details;
      S.inspector = details;
      renderInspector();
      const b = $('.toolbar .iconbtn[aria-label="Details"]');
      if (b) b.setAttribute('aria-pressed', String(details));
    }
    if (sidebar !== fits.sidebar) {
      fits.sidebar = sidebar;
      S.sidebar = sidebar;
      $('#sidebar').dataset.open = String(sidebar);
      const b = $('.toolbar .iconbtn[aria-label="Sidebar"]');
      if (b) b.setAttribute('aria-pressed', String(sidebar));
    }
  }).observe($('#window'));

  // Keys. In a browser tab some of these belong to the browser; in the app's own window they are free.
  document.addEventListener('keydown', (e) => {
    const typing = /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName);
    if (e.key === 'Escape') {
      if ($('.review-menu')) { $('.review-menu').remove(); return; }
      if (shutMenu) { closeMenu(); return; }
      if (S.layer) { closeLayer(); return; }
      if (S.chat.query) { S.chat.query = ''; renderSidebar(); }
      return;
    }
    if (e.metaKey || e.ctrlKey) {
      const k = e.key.toLowerCase();
      const toggleDetails = () => { S.inspector = !S.inspector; renderInspector(); const b = $('.toolbar .iconbtn[aria-label="Details"]'); if (b) b.setAttribute('aria-pressed', String(S.inspector)); };
      const toggleSidebar = () => { S.sidebar = !S.sidebar; $('#sidebar').dataset.open = String(S.sidebar); };
      const act = { n: () => { if (!S.boot && !S.layer) freshOne(); }, k: () => { setMode('chat'); V.search && V.search.focus(); }, i: toggleDetails, s: e.ctrlKey && e.metaKey ? toggleSidebar : null,
        '.': () => { stopReply(); const l = liveRun(); if (l && l.handle) l.handle.stop(); },
        ',': () => openLayer({ kind: 'settings', tab: 'model' }), b: e.shiftKey ? () => openLayer({ kind: 'box' }) : null, 1: () => setMode('chat'), 2: () => setMode('ask'), 3: () => setMode('code') }[k];
      if (act) { e.preventDefault(); act(); }
      return;
    }
    if (typing || e.altKey || LIVE) return;
    if (e.key === ']') step(1);
    else if (e.key === '[') step(-1);
    else if (e.key.toLowerCase() === 't') setTheme(S.theme === 'dark' || (S.theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches) ? 'light' : 'dark');
    else if (e.key.toLowerCase() === 'h') { S.bar = !S.bar; renderReview(); }
  });

  // A file dragged over the window: it goes to Ask (or, in Code, becomes the project).
  let dragDepth = 0;
  const win = $('#window');
  const dropTarget = () => (S.mode === 'code' && S.uses.code ? 'code' : S.uses.ask ? 'ask' : S.uses.code ? 'code' : null);
  win.addEventListener('dragenter', (e) => { e.preventDefault(); if (++dragDepth === 1 && dropTarget()) { S.dropping = true; renderLayer(); } });
  win.addEventListener('dragover', (e) => e.preventDefault());
  win.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; S.dropping = false; renderLayer(); } });
  win.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    S.dropping = false;
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    const mode = dropTarget();
    if (!mode) { renderLayer(); return; }
    const name = file ? file.name : 'notes';
    const folder = !file || (!file.type && !/\.\w+$/.test(name));
    if (LIVE) {
      if (liveRun()) { renderLayer(); return; }
      S[mode].id = null;
      S[mode].live = null;
      const d = S[mode].draft = { ...(S[mode].draft || blankDraft(mode)), source: null, error: null };
      S.mode = mode;
      Sim.refreshBox();
      const refused = () => { d.error = `“${name}” was dropped here, but a page in a browser is not told where a file lives. Choose it with the button, or type its path.`; render(); };
      if (!OWN) { refused(); return; }
      render();
      // the window noted the path of what was dropped before the page heard of the drop
      Sim.own('dropped').then((paths) => {
        if (!paths || !paths.length) { refused(); return; }
        if (mode === 'ask') { Sim.attach(S.ask.scope, paths[0], placed(d)); return; }       // what is dropped is attached to the place that is open
        Sim.describe(paths[0], mode, (source, error) => { if (source) d.source = source; d.error = error || null; if (S.mode === mode && S[mode].draft === d) mountForm(mode); });
      }, refused);
      return;
    }
    S[mode].id = null;
    S[mode].live = null;
    S[mode].draft = { source: { kind: folder ? 'folder' : 'file', name, path: `~/…/${name}`, files: folder ? 26 : 1, chars: file && file.size ? file.size : 278676, leftOut: 0 }, question: '', adapter: mode === 'ask', pace: 'cool', test: '' };
    if (mode === 'ask') Sim.attach(S.ask.scope, S[mode].draft.source);
    S.mode = mode;
    render();
  });

  // ------------------------------------------------------------------ the review bar: not part of the app

  function reset() {
    if (S.chat.handle) S.chat.handle.stop();
    for (const m of ['ask', 'code']) { const l = S[m].live; if (l && l.handle && l.running) { S[m].live = null; l.handle.stop(); } }
    DATA.conversations.splice(0, Infinity, ...structuredClone(PRISTINE.conversations));
    DATA.asks.splice(0, Infinity, ...structuredClone(PRISTINE.asks));
    DATA.codeRuns.splice(0, Infinity, ...structuredClone(PRISTINE.codeRuns));
    Object.assign(cfg.store, PRISTINE.store);
    DATA.box.checked = '2 minutes ago';
    Sim.model = 'ready';
    Sim.hot = false;
    Sim.idle = true;
    Object.assign(S, { mode: 'chat', layer: null, boot: null, switching: false, dropping: false, stopped: false, first: null, uses: { chat: true, ask: true, code: true }, docker: true });
    DATA.archive.splice(0, Infinity);
    DATA.older = cfg.store.conversations - DATA.conversations.length;
    S.chat = { state: Sim.open(37), generating: false, think: false, long: false, query: '', notice: null, handle: null, live: null, prefill: '', held: false, archive: false, renaming: null };
    S.ask = { id: null, draft: null, live: null, nobox: false, filter: '', scope: 'general', naming: false };
    S.code = { id: null, draft: null, live: null, refused: false, filter: '' };
    DATA.projects.general = structuredClone(PRISTINE.projects.general);
    DATA.projects.list.splice(0, Infinity, ...structuredClone(PRISTINE.projects.list));
  }
  const FOLLOW_UP = 'And how do I run only one of those tests?';
  const run = (mode, id) => () => { S.mode = mode; S[mode].id = id; };
  const SCREENS = [
    ['Start', 'first-run', 'The first start: what it runs on', () => { S.boot = 'first'; }],
    ['Start', 'uses', 'Then: what it will be used for', () => { S.boot = 'uses'; S.uses = { chat: true, ask: true, code: false }; }],
    ['Start', 'uses-nodocker', 'The same, on a Mac without Docker', () => { S.boot = 'uses'; S.docker = false; S.uses = { chat: true, ask: false, code: true }; }],
    ['Start', 'loading', 'The model loading', () => { S.boot = 'loading'; }],
    ['Chat', 'chat', 'A conversation', () => {}],
    ['Chat', 'chat-empty', 'A new conversation', () => { S.chat.state = Sim.fresh(); }],
    ['Chat', 'chat-writing', 'A reply being written', () => {}, () => sendMessage(FOLLOW_UP)],
    ['Chat', 'chat-thinking', 'Thinking first', () => {}, () => sendMessage('Is 2880067194370816120 divisible by 8?', { think: true, fraction: 0.5 })],
    ['Chat', 'chat-long', 'A long reply, in bursts', () => {}, () => sendMessage('Write the whole script again, with an option for the level.', { long: true, fraction: 0.4 })],
    ['Chat', 'chat-trim', 'About to be trimmed: send one', () => {
      S.chat.state.messages.forEach((m, i) => { m.in_window = i >= 6; });
      S.chat.state = Sim.state();
      S.chat.prefill = FOLLOW_UP;
    }],
    ['Chat', 'chat-cut', 'Cut off at the reply limit', () => { S.chat.state = Sim.open(34); }],
    ['Chat', 'chat-held', 'Held to cool down', () => { Sim.hot = true; },
      () => sendMessage('Write the whole script again, with an option for the level.', { long: true, fraction: 0.25, holdAfter: 2400 })],
    ['Chat', 'chat-asleep', 'Model unloaded while idle', () => {
      Sim.model = 'asleep';
      S.chat.notice = { text: `The model was unloaded after ${cfg.server.sleep_idle_seconds / 60} minutes without a request, which frees about 7 GB. Your next message reloads it in about a second.`, kind: 'info', icon: 'moon' };
    }],
    ['Chat', 'chat-keep', 'After a reply that waited: keep what the model has read?', () => {
      S.chat.notice = readingOffer({ read_tokens: 2140, seconds: 8.6 });
    }],
    ['Chat', 'chat-search', 'Searching the history', () => { S.chat.query = 'generator'; }],
    ['Chat', 'chat-down', 'Model not answering', () => {
      Sim.model = 'down';
      S.chat.notice = { text: 'The model server is not answering. It is restarted with your next message.', kind: 'crit', actions: [['Restart it now', () => { Sim.model = 'ready'; S.chat.notice = null; render(); }], ['Show the server log', () => {}]] };
    }],
    ['Assistant', 'ask-new', 'A new question', () => { S.mode = 'ask'; }],
    ['Assistant', 'ask-ready', 'Ready to ask', () => { S.mode = 'ask'; Sim.attach('general', DATA.recentSources[0].path); S.ask.draft = { source: null, question: DATA.asks[0].question, adapter: true, pace: 'cool', test: '' }; }],
    ['Assistant', 'ask-project', 'A project', () => { S.mode = 'ask'; S.ask.scope = DATA.projects.list[0].id; }],
    ['Assistant', 'ask-running', 'A run in progress', () => { S.mode = 'ask'; }, () => playRun('ask', DATA.asks[0], 2)],
    ['Assistant', 'ask-answered', 'Answered', run('ask', 'ask-1')],
    ['Assistant', 'ask-subcalls', 'Answered, with sub-calls', run('ask', 'ask-3')],
    ['Assistant', 'ask-guess', 'A best guess at a limit', run('ask', 'ask-4')],
    ['Assistant', 'ask-none', 'No answer', run('ask', 'ask-5')],
    ['Assistant', 'ask-nobox', 'Docker is not running', () => { S.mode = 'ask'; S.ask.nobox = true; S.docker = false; Sim.attach('general', DATA.recentSources[0].path); S.ask.draft = { source: null, question: DATA.asks[0].question, adapter: true, pace: 'cool', test: '' }; }],
    ['Code', 'code-new', 'A new task', () => { S.mode = 'code'; }],
    ['Code', 'code-running', 'A run in progress', () => { S.mode = 'code'; }, () => playRun('code', DATA.codeRuns[0], 3)],
    ['Code', 'code-review', 'Changes to review', run('code', 'code-1')],
    ['Code', 'code-applied', 'Changes written', run('code', 'code-2')],
    ['Code', 'code-refused', 'Refused: a file changed on disk', () => { S.mode = 'code'; S.code.id = 'code-1'; S.code.refused = true; }],
    ['Code', 'code-nothing', 'Nothing changed', run('code', 'code-3')],
    ['More', 'box', 'The box', () => { S.layer = { kind: 'box' }; S.mode = 'ask'; }],
    ['More', 'box-failed', 'The box: a check failed', () => { S.layer = { kind: 'box', failed: true }; S.mode = 'ask'; }],
    ['More', 'settings', 'Settings', () => { S.layer = { kind: 'settings', tab: 'window' }; }],
    ['More', 'settings-uses', 'Settings: what it is used for', () => { S.layer = { kind: 'settings', tab: 'uses' }; }],
    ['More', 'only-chat', 'With chat as the only use', () => { S.uses = { chat: true, ask: false, code: false }; }],
    ['More', 'model', 'The model’s popover', () => { S.layer = { kind: 'model' }; }],
    ['Chat', 'chat-archive', 'The archive', () => { Sim.archive(34, true); Sim.archive(33, true); S.chat.archive = true; }],
    ['More', 'delete-one', 'Delete one conversation', () => { S.layer = { kind: 'delete', id: 36 }; }],
    ['More', 'erase', 'Erase all history', () => { S.layer = { kind: 'erase' }; }],
    ['More', 'keys', 'Keyboard', () => { S.layer = { kind: 'keys' }; }],
    ['More', 'drop', 'A file dragged over the window', () => { S.dropping = true; }],
    ['More', 'stopped', 'After Shut down', () => { S.stopped = true; }],
  ];

  function go(id, quiet) {
    const screen = SCREENS.find((s) => s[1] === id) || SCREENS.find((s) => s[1] === 'chat');
    reset();
    S.screen = screen[1];
    screen[3]();
    render();
    if (screen[4]) screen[4]();
    if (!quiet) history.replaceState(null, '', '#' + screen[1]);
  }
  function step(by) {
    const at = SCREENS.findIndex((s) => s[1] === S.screen);
    go(SCREENS[(at + by + SCREENS.length) % SCREENS.length][1]);
  }

  function renderReview() {
    const bar = $('#review');
    bar.dataset.hidden = String(!S.bar);
    $('#stage').dataset.frame = S.frame ? 'on' : 'off';
    if (LIVE) return;
    const at = SCREENS.findIndex((s) => s[1] === S.screen);
    const cur = SCREENS[at];
    const menu = () => {
      const open = $('.review-menu');
      if (open) { open.remove(); return; }
      const groups = [...new Set(SCREENS.map((s) => s[0]))];
      document.body.append(h('div.review-menu.scroll', { role: 'menu' }, groups.map((g) => h('section', null, h('h4', null, g),
        SCREENS.filter((s) => s[0] === g).map((s) => h('button', { type: 'button', role: 'menuitem', 'aria-current': String(s[1] === S.screen), onclick: () => { $('.review-menu').remove(); go(s[1]); } }, s[2]))))));
    };
    const dark = S.theme === 'dark' || (S.theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
    bar.replaceChildren(...[
      h('button.step', { type: 'button', title: 'The screen before ( [ )', 'aria-label': 'The screen before', onclick: () => step(-1) }, icon('chev', 'r90')),
      h('button.which', { type: 'button', title: 'Every screen', onclick: menu }, h('span', null, `${cur[0]} · ${cur[2]}`), h('small', null, `${at + 1} of ${SCREENS.length}`)),
      h('button.step', { type: 'button', title: 'The next screen ( ] )', 'aria-label': 'The next screen', onclick: () => step(1) }, icon('chev', 'r270')),
      h('span.rule'),
      h('button', { type: 'button', title: 'Light or dark ( T )', onclick: () => setTheme(dark ? 'light' : 'dark') }, icon(dark ? 'sun' : 'moon'), dark ? 'Light' : 'Dark'),
      h('span.group.sizes', null, h('span.rule'),
        Object.entries(SIZES).map(([id, [, , name]]) => h('button', { type: 'button', 'aria-pressed': String(S.frame && S.size === id), onclick: () => { S.frame = true; setSize(id); } }, name)),
        h('button', { type: 'button', 'aria-pressed': String(!S.frame), title: 'Fill the tab, as the app fills its window', onclick: () => { S.frame = !S.frame; renderReview(); } }, 'Fill')),
      h('span.group.about', null, h('span.rule'), h('span.tag', null, 'Design prototype · sample data'))]);
    bar.querySelector('.r90').style.transform = 'rotate(90deg)';
    bar.querySelector('.r270').style.transform = 'rotate(-90deg)';
  }

  // ------------------------------------------------------------------ start

  // The app itself. What it shows first follows from what this Mac has; and what happens without
  // anyone on the page asking for it (the model is loaded, bonsai is stopped) is painted when it comes,
  // in place, so that a message being typed is not disturbed.
  function startLive() {
    const needs = DATA.needs;
    if (DATA.first) S.uses = { chat: true, ask: false, code: false };          // not chosen yet: the page that asks starts from chat
    S.chat.state = Sim.state();
    S.mode = inUse()[0].id;
    S.boot = !needs.model || !needs.engine ? 'first' : DATA.first ? 'uses' : Sim.model === 'loading' || Sim.live().problem ? 'loading' : null;
    Sim.onchange = (what) => {
      if (what === 'gone') { S.stopped = true; S.layer = null; renderLayer(); renderBoot(); paintStatus(); if (OWN) Sim.own('stopped').catch(() => {}); return; }
      if (what === 'conversations' || what === 'runs') { if (!(S.mode === 'chat' && S.chat.query.trim())) paintSideList(); return; }
      if (what === 'box') {
        // Docker has said how the box is: the form's line about it is put in again, in place
        if (V.boxCallout && V.boxCallout.isConnected) { const now = boxCallout(S.mode); V.boxCallout.replaceWith(now); V.boxCallout = now; if (V.formGo) V.formGo(); }
        if (S.layer && S.layer.kind === 'box' && S.layer.running === undefined) renderLayer();
        if (S.boot === 'uses') renderBoot();
        renderInspector();
        return;
      }
      if (S.stopped && !Sim.live().gone) S.stopped = false;
      if (S.boot === 'loading' && Sim.model !== 'loading' && !Sim.live().problem) S.boot = null;
      if (!S.chat.generating) S.chat.state = Sim.state();
      renderBoot();
      paintStatus();
      if (S.mode === 'chat' && V.transcript && !S.chat.generating) paintChat();
      renderInspector();
    };
    window.bonsai = { state: S };
    const going = Sim.going;                    // a run was going on when the page was opened: its events are read again from the start
    if (going) {
      const { mode, ...shown } = going;
      S.uses[mode] = true;
      const run = { ...shown, day: 'Today', when: 'now', turns: [] };
      runsOf(mode).unshift(run);
      followRun(mode, run, 0, (emit) => Sim.follow(0, emit));
    } else render();
  }

  // In the app's own window the bar across the top of the page is the window's title bar. The window's three
  // lights sit in it, where the prototype draws its own, and the page keeps their room free; the window is
  // moved by the bar, and a double click on it zooms the window. A press on a button or a field is the page's.
  if (OWN) {
    document.documentElement.dataset.own = 'true';
    Sim.own('ping').then((it) => {
      if (!it || !(it.lightsEnd > 20)) return;
      lightsEnd = it.lightsEnd;
      document.querySelectorAll('.lights').forEach((room) => { room.style.width = `${lightsEnd - 20}px`; });
    }, () => {});
    const onBar = (e) => e.button === 0 && e.clientY <= 52 && !e.target.closest('button, input, textarea, select, a, label, summary, [role="dialog"], .layer, .popover');
    document.addEventListener('mousedown', (e) => { if (onBar(e)) { e.preventDefault(); Sim.own('drag').catch(() => {}); } });
    document.addEventListener('dblclick', (e) => { if (onBar(e)) Sim.own('zoom').catch(() => {}); });
  }

  document.documentElement.dataset.theme = S.theme;
  setSize(SIZES[S.size] ? S.size : 'default');
  if (LIVE) startLive();
  else {
    window.addEventListener('hashchange', () => go(location.hash.slice(1), true));
    go(location.hash.slice(1) || 'chat', true);
    window.bonsaiPrototype = { go, screens: SCREENS.map((s) => s[1]), state: S };
  }
})();
