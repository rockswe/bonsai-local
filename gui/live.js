// The real back end. It stands where data.js and sim.js stand in the design prototype, and gives
// app.js the same two things in the same shapes: DATA, what the window is drawn from, and Sim, what
// it can ask for. Here both come from bonsai itself (bonsai/web.py), on this machine.
//
// bonsai/window.py puts this file in the place of the prototype's two when it serves the page, and
// writes what the window starts from into the page (the element with the id "start"), so the first
// picture needs no request. After that:
//
//   GET  /api/live            once a second while the window is looked at: the model and the machine
//   POST /api/send            a message; the reply comes as a stream of lines
//   POST /api/run             a question for the assistant or a task for the coding agent;
//   GET  /api/run/events      ... what happens in it comes as a stream of lines too, and can be read again
//
// Every call carries the token that only this page was given. Nothing here reaches another machine.

(() => {
  'use strict';
  const start = JSON.parse(document.getElementById('start').textContent);
  const token = start.token;
  const cfg = start.config;                    // app.js keeps this object, so it is changed in place and never replaced

  // ------------------------------------------------------------------ asking

  async function api(path, body) {
    const res = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST', cache: 'no-store',
      headers: body === undefined ? { 'X-Bonsai-Token': token } : { 'X-Bonsai-Token': token, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    let data = null;
    try { data = await res.json(); } catch (e) { /* no body, or not JSON */ }
    if (!res.ok) {
      const err = new Error((data && data.error) || `bonsai answered ${res.status}`);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }
  // A stream of lines, each one JSON: `each` gets them as they come.
  async function lines(path, body, each, signal) {
    const res = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST', cache: 'no-store', signal,
      headers: body === undefined ? { 'X-Bonsai-Token': token } : { 'X-Bonsai-Token': token, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!res.ok) {
      let data = null;
      try { data = await res.json(); } catch (e) { /* not JSON */ }
      const err = new Error((data && data.error) || `bonsai answered ${res.status}`);
      err.status = res.status;
      throw err;
    }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let held = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      held += decoder.decode(value, { stream: true });
      let at;
      while ((at = held.indexOf('\n')) >= 0) {
        const line = held.slice(0, at);
        held = held.slice(at + 1);
        if (line.trim()) each(JSON.parse(line));
      }
    }
    if (held.trim()) each(JSON.parse(held));
  }
  const sentence = (e) => { const t = String((e && e.message) || e || 'Something went wrong'); return /[.!?]$/.test(t) ? t : t + '.'; };

  // The app's own window (app/bonsai.swift) answers to this name; a browser's tab has no such thing. What
  // it is asked for is what a page cannot do by itself: move the window, say where a dropped file lives,
  // show the Mac's sheet for choosing a file. `own` gives the answer, or fails where there is no window to ask.
  const shell = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.bonsai;
  const own = (what, more) => (shell ? shell.postMessage({ do: what, ...(more || {}) }) : Promise.reject(new Error('this is not the app\'s own window')));

  // ------------------------------------------------------------------ days and times, as the lists show them

  const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const pad = (n) => String(n).padStart(2, '0');
  const iso = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  const daysAgo = (d) => { const n = new Date(); return Math.round((Date.UTC(n.getFullYear(), n.getMonth(), n.getDate()) - Date.UTC(d.getFullYear(), d.getMonth(), d.getDate())) / 864e5); };
  function listed(when) {
    const d = new Date(when), ago = daysAgo(d);
    return {
      day: ago <= 0 ? 'Today' : ago === 1 ? 'Yesterday' : 'Earlier',
      when: ago <= 0 ? when.slice(11, 16) : ago < 7 ? WEEKDAYS[d.getDay()] : `${d.getDate()} ${MONTHS[d.getMonth()]}${ago > 300 ? ' ' + d.getFullYear() : ''}`,
    };
  }

  // ------------------------------------------------------------------ what the window is drawn from

  const DATA = {
    config: cfg, conversations: [], older: 0, archive: [], archiveOlder: 0, replies: null,
    asks: [], codeRuns: [], recentSources: [], recentProjects: [],
    projects: { general: { id: 'general', name: 'General', sources: [] }, list: [] },
    box: { ready: false, why: '', docker: '', image: '', checked: null, seconds: 0, given: [], shared: [], checks: [] },
    needs: start.needs, uses: start.uses, first: start.first,
  };
  // The list of conversations and the archive, each with how many older ones there are beyond what was asked for.
  function takeConversations(got) {
    const shown = (c) => ({ id: c.id, title: c.title, created_at: c.last_at, messages: null, count: c.messages, ...listed(c.last_at) });
    DATA.conversations.splice(0, Infinity, ...got.list.map(shown));
    DATA.older = got.more;
    DATA.archive.splice(0, Infinity, ...got.archive.list.map((c) => ({ ...shown(c), archived: true })));
    DATA.archiveOlder = got.archive.more;
  }
  function takeRuns(got) {
    const shown = (r) => Object.assign(r, listed(r.created_at));
    // a run that is on the page already keeps its turns: they are asked for one run at a time
    const keep = (list, fresh) => fresh.map((r) => { const old = list.find((x) => x.id === r.id); return shown(old && old.turns && !r.turns ? { ...r, turns: old.turns } : r); });
    DATA.asks.splice(0, Infinity, ...keep(DATA.asks, got.asks));
    DATA.codeRuns.splice(0, Infinity, ...keep(DATA.codeRuns, got.codeRuns));
    DATA.recentSources.splice(0, Infinity, ...got.recentSources);
    DATA.recentProjects.splice(0, Infinity, ...got.recentProjects);
  }
  // The assistant's places: General with what is attached to it, and every project with its own.
  function takeProjects(got) { DATA.projects.general = got.general; DATA.projects.list.splice(0, Infinity, ...got.projects); }
  function takeBox(got) { Object.keys(DATA.box).forEach((k) => delete DATA.box[k]); Object.assign(DATA.box, got); }
  function takeConfig(got) {
    for (const [name, value] of Object.entries(got)) {
      if (value && typeof value === 'object' && !Array.isArray(value) && cfg[name] && typeof cfg[name] === 'object') Object.assign(cfg[name], value);
      else cfg[name] = value;
    }
  }

  // What the store does not keep about a message, remembered for as long as the window is open:
  // that it was asked with Think first or as a long reply, and the reasoning, which is shown but never stored.
  // Each is kept with its conversation: the number of a deleted message is given out again, and what
  // was remembered for the old one must not be shown on the new.
  const extras = new Map();
  let state = null, live = start.live;
  function take(got) {
    for (const m of got.messages) {
      const x = extras.get(m.id);
      if (!x) continue;
      if (x.asked) m.asked = x.asked;
      if (x.reasoning) m.reasoning = x.reasoning;
      if (x.long && m.stats) m.stats.long = true;
    }
    state = got;
    Object.assign(cfg.store, { messages: got.store.messages, conversations: got.store.conversations });
    cfg.system_tokens = got.context.system_tokens;
    return state;
  }
  take(start.state);
  takeConversations(start.conversations);
  if (start.runs) takeRuns(start.runs);
  if (start.box) takeBox(start.box);
  if (start.projects) takeProjects(start.projects);

  // app.js sets this: it is called when something changed that nobody on the page asked for
  let onchange = () => {};
  const changed = (what) => { try { onchange(what); } catch (e) { console.error(e); } };

  // ------------------------------------------------------------------ the model and the machine, once a second

  let misses = 0, gone = false, quitting = false, waited = 0;
  const modelOf = (l) => (l.loading ? 'loading' : !l.model_reachable ? (l.unloaded ? 'asleep' : 'down') : l.model_sleeping ? 'asleep' : 'ready');
  async function poll() {
    if (quitting || document.hidden) return;
    if (gone && ++waited % 5) return;           // bonsai has stopped: it is looked for less often, in case it is started again
    try {
      const before = modelOf(live) + (live.problem || '') + (live.run ? live.run.id + live.run.running : '');
      live = await api('/api/live');
      if (live.reading && cfg.reading) Object.assign(cfg.reading, live.reading);       // how much is kept on disk: Settings says it
      misses = 0;
      const wasGone = gone;
      gone = false;
      if (wasGone || before !== modelOf(live) + (live.problem || '') + (live.run ? live.run.id + live.run.running : '')) {
        if (!state.conversation_id && !live.loading && !live.problem) take(await api('/api/state'));      // the model has just been loaded
        changed('live');
      }
    } catch (e) {
      if (e.status === 403) { location.reload(); return; }       // bonsai was started again: this page's token is the old one
      if (++misses >= 3 && !gone) { gone = true; changed('gone'); }
    }
  }
  setInterval(poll, 1000);
  document.addEventListener('visibilitychange', poll);

  // ------------------------------------------------------------------ chat

  // The newest of each are asked for, up to a number that "Show older" raises.
  const STEP = 200, upTo = { list: STEP, archive: STEP };
  function refreshConversations() {
    return api(`/api/conversations?limit=${upTo.list}&archived=${upTo.archive}`).then((got) => { takeConversations(got); changed('conversations'); }).catch(() => {});
  }
  const older = (archived, then) => { upTo[archived ? 'archive' : 'list'] += STEP; refreshConversations().then(() => then && then()); };

  function send(text, opts, emit) {
    const think = !!opts.think, long = !!opts.long && !think;
    const inWindow = new Set(state.messages.filter((m) => m.in_window).map((m) => m.id));
    const known = new Set(state.messages.map((m) => m.id));
    // The message is on the page at once. The store gives it its number and its exact size when the turn is logged.
    const mine = { id: 'sending', role: 'user', content: text, created_at: iso(new Date()), tokens: Math.max(4, Math.round(text.length / 3.6)) + 17,
                   cut_off: false, in_window: true, asked: { think, long } };
    const c = state.context;
    state = { ...state, generating: true, messages: [...state.messages, mine],
              context: { ...c, window_tokens: c.window_tokens + mine.tokens, messages_in_window: c.messages_in_window + 1, messages_total: c.messages_total + 1 } };
    let reasoning = '', ended = false;
    const finish = (ev) => { if (!ended) { ended = true; emit(ev); refreshConversations(); } };
    const each = (ev) => {
      if (ev.type === 'reasoning') reasoning += ev.piece;
      if (ev.type === 'text' || ev.type === 'reasoning') { emit(ev); return; }
      if (ev.type === 'notice') {
        const held = /^Holding the model still/.test(ev.message);
        emit({ type: 'notice', message: ev.message, kind: held ? 'warn' : 'info', icon: held ? 'thermo' : undefined, held });
        return;
      }
      if (ev.type === 'done') {
        for (const m of ev.state.messages) {
          if (known.has(m.id)) continue;
          if (m.role === 'user') extras.set(m.id, { conversation: ev.state.conversation_id, asked: { think, long } });
          else extras.set(m.id, { conversation: ev.state.conversation_id, long, reasoning: reasoning.trim() });
        }
        take(ev.state);
        const left = [...inWindow].filter((id) => { const m = state.messages.find((x) => x.id === id); return m && !m.in_window; });
        finish({ type: 'done', stop: ev.stop, state, left, offer: ev.offer });
      } else if (ev.type === 'error') {
        api('/api/state').then(take, () => { state = { ...state, generating: false, messages: state.messages.filter((m) => m !== mine) }; })
          .then(() => finish({ type: 'error', message: ev.message, state }));
      }
    };
    lines('/api/send', { text, think, long }, each).then(
      () => { if (!ended) each({ type: 'error', message: 'The reply ended before it was finished.' }); },
      (e) => each({ type: 'error', message: e.status === 409 ? 'bonsai is busy with something else just now.' : sentence(e) }));
    return { stop() { api('/api/stop', {}).catch(() => {}); } };
  }

  // Each of these changes what the window shows once bonsai has answered: `then` gets the new state, or an error as its second value.
  const stateFrom = (path, body, then) => {
    api(path, body).then((got) => { take(got); then && then(state); }, (e) => { then && then(state, sentence(e)); });
    return state;
  };
  const open = (id, then) => stateFrom('/api/open', { id }, then);
  const fresh = (then) => stateFrom('/api/new', {}, (s, err) => { refreshConversations(); then && then(s, err); });
  const erase = (then) => { extras.clear(); return stateFrom('/api/reset', {}, (s, err) => { refreshConversations(); then && then(s, err); }); };
  // One conversation is deleted, with its text. If it was the open one, the state that comes back is a new, empty conversation.
  const eraseOne = (id, then) => stateFrom('/api/delete', { id }, (s, err) => {
    if (!err) {
      for (const [message, x] of extras) if (x.conversation === id) extras.delete(message);
      unlist(id);
    }
    refreshConversations();
    then && then(s, err);
  });
  // off the list (or out of the archive) at once; both are asked for again
  const unlist = (id) => { for (const list of [DATA.conversations, DATA.archive]) { const at = list.findIndex((c) => c.id === id); if (at >= 0) list.splice(at, 1); } };
  // Into the archive, or back to the list. If the open one is put away, the state that comes back is a new, empty conversation.
  const archive = (id, on, then) => stateFrom('/api/archive', { id, on }, (s, err) => {
    if (!err) unlist(id);
    refreshConversations();
    then && then(s, err);
  });
  // A name for a conversation; an empty one gives it its first message back. It changes nothing the model reads,
  // so it is given at any time. `then` gets an error, or nothing and the name as bonsai keeps it.
  const rename = (id, title, then) => api('/api/rename', { id, title }).then((got) => {
    if (state.conversation_id === id) state.title = got.title;
    refreshConversations();
    then && then(null, got.title);
  }, (e) => { then && then(sentence(e)); });
  const setAdapter = (on, then) => stateFrom('/api/adapter', { on }, then);
  const setAbliterated = (on, then) => stateFrom('/api/model', { abliterated: on }, then);

  // Stored messages that hold the words, in every conversation: `then` gets { hits, messages, conversations }.
  function search(words, then) {
    api('/api/search?q=' + encodeURIComponent(words)).then((got) => {
      const titles = new Map(DATA.conversations.map((c) => [c.id, c]));
      then({
        messages: got.messages, conversations: got.conversations,
        hits: got.hits.map((hit) => {
          // the words that were found stand between two marks (bonsai/store.py::SEARCH_MARKS)
          const parts = [];
          hit.piece.split('\u0002').forEach((piece, i) => {
            if (!i) { if (piece) parts.push({ text: piece }); return; }
            const [found, rest] = piece.split('\u0003');
            parts.push({ text: found, found: true });
            if (rest) parts.push({ text: rest });
          });
          return { conversation: hit.conversation_id, message: hit.id, role: hit.role, in_window: hit.in_window, archived: hit.archived, parts,
                   when: (titles.get(hit.conversation_id) || {}).day === 'Today' ? hit.created_at.slice(11, 16) : listed(hit.created_at).when };
        }),
      });
    }, () => then({ hits: [], messages: 0, conversations: 0 }));
  }

  // ------------------------------------------------------------------ the model, the settings, the app itself

  const liveFrom = (path, then) => { api(path, {}).then((got) => { live = got; then && then(); }, (e) => { then && then(sentence(e)); }); };
  const unload = (then) => liveFrom('/api/unload', then);
  const load = (then) => liveFrom('/api/load', then);

  // One setting, written to the config file. `then` gets nothing, or why it was not changed.
  function set(section, key, value, then) {
    api('/api/setting', { section, key, value }).then((got) => {
      takeConfig(got.config);
      Object.assign(DATA.uses, got.uses);
      DATA.first = false;
      if (section === 'budget') api('/api/state').then(take).then(() => then && then(), () => then && then());
      else then && then();
    }, (e) => { then && then(sentence(e)); });
  }

  function quit(then) {
    quitting = true;
    api('/api/quit', {}).catch(() => {}).then(() => then && then());
  }
  const reveal = (what, id) => { api('/api/reveal', { what, id }).catch(() => {}); };
  // The code of a reply, saved where the Mac's own dialog says. `then` gets the path, or nothing (and why, unless the dialog was closed).
  const saveCode = (text, lang, then) => api('/api/save-code', { text, lang }).then((got) => then(got.saved || null), (e) => then(null, sentence(e)));

  // ------------------------------------------------------------------ the assistant and the coding agent

  const refreshRuns = () => api('/api/runs').then((got) => { takeRuns(got); changed('runs'); }).catch(() => {});
  const refreshBox = () => api('/api/box').then((got) => { takeBox(got); changed('box'); }).catch(() => {});

  // A stored run with its turns. `then` gets the run, or nothing and an error.
  function run(mode, id, then) {
    const list = mode === 'ask' ? DATA.asks : DATA.codeRuns;
    const had = list.find((r) => r.id === id);
    if (had && had.turns) { then(had); return; }
    api(`/api/run?mode=${mode}&id=${encodeURIComponent(id)}`).then((got) => {
      const at = list.findIndex((r) => r.id === id);
      const whole = Object.assign(at >= 0 ? list[at] : {}, got, listed(got.created_at));
      if (at < 0) list.unshift(whole);
      then(whole);
    }, (e) => then(null, sentence(e)));
  }

  // The events of the run that is going on, from the one numbered `after` on. A reload of the page reads them again from the start.
  function follow(after, emit) {
    const stopper = new AbortController();
    let seen = after, ended = false, tries = 0;
    const read = () => lines(`/api/run/events?after=${seen}`, undefined, (ev) => {
      seen = ev.n + 1;
      tries = 0;
      if (ev.type === 'result') { ended = true; if (ev.run) Object.assign(ev.run, listed(ev.run.created_at)); }
      emit(ev);
      if (ended) { refreshRuns(); api('/api/projects').then(takeProjects, () => {}); api('/api/state').then(take).then(() => changed('live'), () => {}); }
    }, stopper.signal).then(
      () => { if (!ended && tries++ < 5) setTimeout(read, 400); },
      (e) => { if (!ended && e.name !== 'AbortError' && tries++ < 5) setTimeout(read, 1200); });
    read();
    return { stop() { api('/api/stop', {}).catch(() => {}); } };
  }
  // Start a run. `emit` gets { type: 'started', id } first, or { type: 'refused', message } and nothing more.
  function begin(mode, draft, emit) {
    let handle = null, stopped = false;
    // a question is asked in one of the assistant's places; a change is made to the folder that is named
    const about = mode === 'ask' && draft.scope !== undefined ? { scope: draft.scope } : { path: draft.source.path };
    api('/api/run', { mode, ...about, question: draft.question, adapter: !!draft.adapter, abliterated: !!draft.abliterated, pace: draft.pace, test: draft.test || '' }).then(
      (got) => { emit({ type: 'started', id: got.id, run: got.run }); handle = follow(0, emit); if (stopped) handle.stop(); },
      (e) => emit({ type: 'refused', message: sentence(e) }));
    return { stop() { stopped = true; if (handle) handle.stop(); } };
  }

  // Write a run's changes to its folder. `then` gets what was written, or nothing and why not.
  function apply(id, then) {
    api('/api/apply', { id }).then((got) => { refreshRuns(); then(got.applied); }, (e) => then(null, sentence(e), (e.data && e.data.problems) || []));
  }
  // A file or folder, chosen in the Mac's own dialog (`kind` is "file" or "folder") or named by its path.
  // In the app's own window the dialog is a sheet on that window; in a browser bonsai itself opens one.
  const describe = (path, mode, then) => api('/api/source', { path, mode }).then((got) => then(got.source), (e) => then(null, sentence(e)));
  const choose = (kind, mode, then) => {
    if (!shell) { api('/api/choose', { kind, mode }).then((got) => then(got.source || null), (e) => then(null, sentence(e))); return; }
    const folder = mode === 'code' || kind === 'folder';
    own('choose', { kind: folder ? 'folder' : 'file', prompt: mode === 'code' ? 'Choose the project\u2019s folder' : folder ? 'Choose a folder to ask about' : 'Choose a file to ask about' })
      .then((path) => (path ? describe(path, mode, then) : then(null)), (e) => then(null, sentence(e)));
  };

  // The assistant's places. Each of these changes one, and `then` gets nothing and what bonsai answered, or why it was not done.
  const place = (path, body, then) => api(path, body).then((got) => { takeProjects(got); if (then) then(null, got); }, (e) => { if (then) then(sentence(e)); });
  const project = (what, then) => place('/api/project', what, then);            // { do: 'create' | 'rename' | 'note' | 'general' | 'delete', ... }
  const attach = (scope, path, then) => place('/api/attach', { scope, path }, then);
  const detach = (scope, id, then) => place('/api/detach', { scope, id }, then);
  // A file or folder chosen in the Mac's own dialog: a sheet on the app's own window, or the dialog bonsai opens for a browser.
  const attachChosen = (scope, kind, then) => {
    if (!shell) { place('/api/attach', { scope, kind }, then); return; }
    own('choose', { kind, prompt: kind === 'folder' ? 'Choose a folder to attach' : 'Choose a file to attach' })
      .then((path) => (path ? attach(scope, path, then) : then(null, { cancelled: true })), (e) => then(sentence(e)));
  };

  // The box's own test: `onCheck` gets each check as it comes in, `then` is called at the end (with an error if it could not run).
  function boxCheck(onCheck, then) {
    let failed = null;
    lines('/api/box/check', {}, (ev) => {
      if (ev.type === 'check') onCheck(ev.i, ev);
      else if (ev.type === 'done') takeBox(ev.box);
      else if (ev.type === 'error') failed = ev.message;
    }).then(() => then(failed), (e) => then(sentence(e)));
  }
  const boxDo = (path, then) => api(path, {}).then((got) => { takeBox(got); then(); }, (e) => refreshBox().then(() => then(sentence(e))));

  window.DATA = DATA;
  window.Sim = {
    LIVE: true, STILL: false, RUN_SPEED: 1, OWN: !!shell, own,
    now: () => new Date(),
    state: () => state, live: () => ({ ...live, gone }),
    send, open, fresh, erase, eraseOne, archive, rename, older, search, setAdapter, setAbliterated, unload, load, set, quit, reveal, saveCode,
    run, begin, follow, apply, choose, describe, boxCheck, refreshBox, refreshRuns, project, attach, attachChosen, detach,
    startDocker: (then) => boxDo('/api/docker/start', then), buildBox: (then) => boxDo('/api/box/setup', then),
    log: (then) => api('/api/log').then((got) => then(got.text), (e) => then(sentence(e))),
    get model() { return modelOf(live); },
    get adapterOn() { return !!state.adapter.on; },
    // the run that was going on when the page was opened, as bonsai shows it, or nothing
    get going() { const at = start.live.run; return start.run && at && at.running ? { ...start.run, mode: at.mode } : null; },
    set onchange(fn) { onchange = fn; },
  };
})();
