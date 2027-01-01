// The pretend back end. It stands where bonsai/web.py and the loop of bonsai/rlm.py would stand, and
// speaks in their shapes, so that app.js is written against the real thing:
//
//   Sim.state()            what GET /api/state returns (messages, context, store, adapter)
//   Sim.live()             what GET /api/live returns (generating, model_sleeping, machine)
//   Sim.send(text, opts)   the stream of POST /api/send: text, reasoning, notice, error, done
//   Sim.play(run, opts)    a run of ask or code as rlm.run reports it: turn, text, reply, sub, output,
//                          limit, and at the end the result
//
// The app itself has live.js in this file's place (see bonsai/window.py), with the same names.
// Where the real one answers later, these take a function to call with the answer, and call it at once.
//
// Chat is played at the speed the 9B has on an M3 Pro (about 27 tokens a second). A run of ask or
// code would take minutes, so it is played faster, and the clock shown for it runs ahead to match.

window.Sim = (() => {
  'use strict';
  const cfg = DATA.config;
  const query = new URLSearchParams(location.search);
  const STILL = query.has('still');            // for pictures: nothing moves by itself
  const RUN_SPEED = 9;                         // a run's clock against the real one

  // ------------------------------------------------------------------ the machine

  const machine = { watts: 9.2, cpu: 47.5, fan: 0, pressure: 31, swap: 0.4 };
  let load = 0;                                // 0 at rest, about 0.36 when paced, 1 flat out
  let forcedHot = false;                       // the "held for heat" screen
  let following = false;                       // a run is being played: its own record gives the readings
  function step() {
    if (following) { machine.cpu += (Math.random() - 0.5) * 0.6; machine.watts += (Math.random() - 0.5) * 0.6; return; }
    const target = forcedHot ? 79 : 47 + load * 43;
    machine.cpu += (target - machine.cpu) * (load > 0 || forcedHot ? 0.06 : 0.035) + (Math.random() - 0.5) * 0.5;
    const watts = 9 + load * 31;
    machine.watts += (watts - machine.watts) * 0.45 + (Math.random() - 0.5) * 0.7;
    machine.fan = forcedHot ? 2540 : machine.cpu > 70 ? Math.round(2500 + (machine.cpu - 70) * 150) : machine.cpu > 63 && machine.fan ? 2500 : 0;
    machine.pressure = Math.round(31 + load * 9 + Math.random() * 2);
  }
  if (!STILL) setInterval(step, 1000);

  let model = 'ready';                         // ready, asleep, loading, reloading, down
  let generating = false;
  let adapterOn = true;        // the chat starts with the trained adapter ([chat] adapter, 2026-12-13)

  function live() {
    return {
      generating, model_reachable: model !== 'down', model_sleeping: model === 'asleep',
      machine: { system_watts: machine.watts, cpu_temp: machine.cpu, gpu_temp: machine.cpu - 2.4, fan_rpm: machine.fan,
                 memory_pressure: machine.pressure, swap_gb: machine.swap },
    };
  }

  // ------------------------------------------------------------------ chat

  let conversation = DATA.conversations[0];
  // The archive: conversations taken out of the list, kept whole. And how many older conversations the store
  // holds beyond the samples: "Show older" makes samples of those as well.
  DATA.archive = [];
  DATA.archiveOlder = 0;
  DATA.older = cfg.store.conversations - DATA.conversations.length;
  const everyConversation = () => [...DATA.conversations, ...DATA.archive];
  const newestFirst = (list) => list.sort((a, b) => b.id - a.id);
  let nextId = 9000;
  // the sample's own clock: it is 14:53 on the day of the samples when the page opens, and runs on from there
  const opened = performance.now();
  const clock = () => {
    const s = 14 * 3600 + 53 * 60 + Math.floor((performance.now() - opened) / 1000);
    const p = (n) => String(n).padStart(2, '0');
    return `2026-11-26T${p(Math.floor(s / 3600) % 24)}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}`;
  };
  const tokensOf = (text, overhead) => Math.max(4, Math.round(text.length / 3.6)) + overhead;

  // bonsai/prompt.py::choose_window_start, line for line
  function chooseWindowStart(messages, high, low) {
    const total = messages.reduce((n, m) => n + m.tokens, 0);
    if (total <= high) return null;
    const starts = messages.map((m, i) => (m.role === 'user' ? i : -1)).filter((i) => i >= 0);
    if (starts.length <= 1) return null;
    for (const start of starts.slice(1)) {
      if (messages.slice(start).reduce((n, m) => n + m.tokens, 0) <= low) return messages[start].id;
    }
    return messages[starts[starts.length - 1]].id;
  }

  function state() {
    const messages = conversation.messages;
    const inWindow = messages.filter((m) => m.in_window);
    const b = cfg.budget;
    return {
      version: cfg.version, model: cfg.model.file, conversation_id: conversation.id, messages,
      context: {
        window_tokens: cfg.system_tokens + inWindow.reduce((n, m) => n + m.tokens, 0), system_tokens: cfg.system_tokens,
        window_high: b.window_high, window_low: b.window_low, model_limit: cfg.server.context,
        reply_max: b.reply_max, long_max: b.long_max, messages_in_window: inWindow.length, messages_total: messages.length,
      },
      archived: DATA.archive.includes(conversation), title: conversation.named || null,
      store: { ...cfg.store }, generating, energy_available: true,
      adapter: { available: true, on: adapterOn, name: cfg.model.adapter },
    };
  }

  const answer = (then) => { const s = state(); if (then) then(s); return s; };
  function open(id, then) { conversation = everyConversation().find((c) => c.id === id) || conversation; return answer(then); }
  function fresh(then) {
    const c = { id: Math.max(0, ...everyConversation().map((x) => x.id)) + 1, day: 'Today', when: clock().slice(11, 16), title: '', messages: [] };
    DATA.conversations.unshift(c);
    cfg.store.conversations += 1;
    conversation = c;
    return answer(then);
  }
  function erase(then) {
    DATA.conversations.splice(0, Infinity);
    DATA.archive.splice(0, Infinity);
    DATA.older = 0;
    cfg.store.messages = 0;
    cfg.store.conversations = 0;
    return fresh(then);
  }
  function eraseOne(id, then) {
    const from = [DATA.conversations, DATA.archive].find((list) => list.some((c) => c.id === id));
    if (!from) return answer(then);
    const [gone] = from.splice(from.findIndex((c) => c.id === id), 1);
    cfg.store.messages -= gone.messages.length;
    cfg.store.conversations -= 1;
    return gone === conversation ? fresh(then) : answer(then);
  }
  // Into the archive, or back to the list. Nothing of the conversation changes; the open one is followed by a new one.
  function archive(id, on, then) {
    const from = on ? DATA.conversations : DATA.archive, to = on ? DATA.archive : DATA.conversations;
    const at = from.findIndex((c) => c.id === id);
    if (at < 0) return answer(then);
    const [moved] = from.splice(at, 1);
    moved.archived = on;
    to.push(moved);
    newestFirst(to);
    return on && moved === conversation ? fresh(then) : answer(then);
  }
  // A name for a conversation; an empty one gives it its first message back.
  function rename(id, title, then) {
    const c = everyConversation().find((x) => x.id === id);
    if (!c) { if (then) then('There is no such conversation.'); return; }
    c.named = title.replace(/\s+/g, ' ').trim().slice(0, 200) || null;
    c.title = c.named || (c.messages[0] ? c.messages[0].content : '');
    if (then) then(null, c.named);
  }
  // The older conversations of the store: samples of them, two messages each.
  const OLDER = ['How do I undo my last git commit?', 'A polite way to ask for a deadline extension', 'What is the difference between a process and a thread?',
    'Convert 72 °F to Celsius', 'Explain a closure in one paragraph', 'Why is my CSS grid overflowing its container?', 'A regular expression for a date like 2026-11-21'];
  function older(archived, then) {
    if (!archived) {
      const oldest = Math.min(...everyConversation().map((c) => c.id), cfg.store.conversations + 1);
      for (let i = 0; i < DATA.older; i++) {
        const id = oldest - 1 - i, day = 20 - Math.floor(i / 2), at = `2026-11-${String(Math.max(1, day)).padStart(2, '0')}T${String(9 + (i * 5) % 11).padStart(2, '0')}:${String((i * 17) % 60).padStart(2, '0')}:00`;
        const title = OLDER[i % OLDER.length];
        const asked = { id: nextId++, role: 'user', content: title, created_at: at, tokens: tokensOf(title, 17), cut_off: false, in_window: true, asked: { think: false, long: false } };
        const reply = { id: nextId++, role: 'assistant', content: 'A sample of an older reply: the prototype has no model behind it.', created_at: at, tokens: 30, cut_off: false, in_window: true,
          stats: { think: 0, long: false, adapter: null, read_tokens: 40, first_token_ms: 330, reply_tokens: 18, reply_ms: 690, wall_ms: 1080, energy_j: 43, stop: 'eos', trimmed: 0 } };
        DATA.conversations.push({ id, day: 'Earlier', when: `${Math.max(1, day)} Nov`, title,
          messages: [asked, reply] });
      }
      DATA.older = 0;
    }
    if (then) then();
  }
  // Every sample message is looked through for the words: what the store's full-text index does for the real one.
  function search(q, then) {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    const found = [];
    for (const c of everyConversation()) for (const m of c.messages) {
      const text = m.content.toLowerCase();
      if (words.every((w) => text.includes(w))) found.push({ c, m });
    }
    then({
      messages: found.length, conversations: new Set(found.map((x) => x.c.id)).size,
      hits: found.slice(0, 40).map(({ c, m }) => {
        const at = m.content.toLowerCase().indexOf(words[0]);
        const from = Math.max(0, at - 26);
        const piece = m.content.slice(from, at + 90).replace(/\s+/g, ' ');
        const cut = at - from - (m.content.slice(from, at).length - m.content.slice(from, at).replace(/\s+/g, ' ').length);
        return { conversation: c.id, message: m.id, role: m.role, in_window: m.in_window, archived: DATA.archive.includes(c), when: c.day === 'Today' ? m.created_at.slice(11, 16) : c.when,
                 parts: [{ text: (from ? '…' : '') + piece.slice(0, cut) }, { text: piece.slice(cut, cut + words[0].length), found: true }, { text: piece.slice(cut + words[0].length) }] };
      }),
    });
  }

  // Break a text into the pieces a stream would bring: a few characters each.
  function pieces(text) {
    const out = [];
    for (let i = 0; i < text.length;) {
      const n = 2 + Math.floor(Math.random() * 4);
      out.push(text.slice(i, i + n));
      i += n;
    }
    return out;
  }

  let replyTurn = 0;
  function send(text, opts, emit) {
    const think = !!opts.think, long = !!opts.long && !think;
    const sample = think ? DATA.replies.think.answer : long ? DATA.replies.long : DATA.replies.plain[replyTurn++ % DATA.replies.plain.length];
    const reasoning = think ? DATA.replies.think.reasoning : '';
    const user = { id: nextId++, role: 'user', content: text, created_at: clock(), tokens: tokensOf(text, 17), cut_off: false, in_window: true, asked: { think, long } };
    conversation.messages.push(user);
    if (DATA.archive.includes(conversation)) archive(conversation.id, false);       // written in again: it is back in the list
    if (!conversation.title) conversation.title = text;
    conversation.when = user.created_at.slice(11, 16);
    cfg.store.messages += 1;

    let stopped = false, timer = 0, got = '', thought = '';
    const started = performance.now();
    const firstToken = 300 + Math.random() * 90;
    generating = true;
    load = long ? 0.36 : 1;
    // Let go while idle, the model holds nothing of the conversation: it is read again, or what it had read is taken back from disk.
    const woke = model === 'asleep', kept = cfg.reading.keep === 'on';
    const reread = state().context.window_tokens;
    if (woke) {
      emit({ type: 'notice', message: kept ? 'The model was unloaded while idle. Reloading it, with what it had read of the conversation.'
        : 'The model was unloaded while idle. Reloading it and re-reading the conversation.' });
      model = 'ready';
    }

    const queue = [...pieces(reasoning).map((p) => ['reasoning', p]), ...pieces(sample).map((p) => ['text', p])];
    const finish = (stop) => {
      generating = false;
      load = 0;
      const wall = performance.now() - started;
      let assistant = null;
      if (got.trim()) {
        const replyTokens = tokensOf(got, 0) + (think ? tokensOf(thought, 0) : 0);
        assistant = { id: nextId++, role: 'assistant', content: got, created_at: clock(), tokens: tokensOf(got, 12), cut_off: stop !== 'eos', in_window: true };
        assistant.stats = {
          think: think ? 1 : 0, long, adapter: adapterOn ? cfg.model.adapter : null, read_tokens: user.tokens + 4,
          prompt_tokens: state().context.window_tokens, first_token_ms: firstToken, reply_tokens: replyTokens,
          reply_ms: Math.max(1, wall - firstToken), wall_ms: wall, energy_j: Math.round(wall / 1000 * (long ? 20 : 39.5)), stop, trimmed: 0,
        };
        if (thought) assistant.reasoning = thought.trim();
        conversation.messages.push(assistant);
        cfg.store.messages += 1;
      }
      // the normal trim: past the high mark, whole exchanges go from the front, down to the low mark
      const windowNow = conversation.messages.filter((m) => m.in_window);
      const keepFrom = chooseWindowStart(windowNow, cfg.budget.window_high - cfg.system_tokens, cfg.budget.window_low - cfg.system_tokens);
      let left = [];
      if (keepFrom !== null) {
        left = windowNow.filter((m) => m.id < keepFrom).map((m) => m.id);
        for (const m of conversation.messages) if (m.id < keepFrom) m.in_window = false;
        if (assistant) assistant.stats.trimmed = 1;
      }
      // not decided yet whether readings are kept: the window asks, after the reply that waited for one
      const offer = woke && cfg.reading.keep === 'ask' && reread >= 400 ? { read_tokens: reread, seconds: Math.round(reread / 25) / 10 } : undefined;
      emit({ type: 'done', stop, state: state(), left, offer });
    };
    let heldOnce = false;
    const next = () => {
      if (stopped) return;
      if (!queue.length) { finish('eos'); return; }
      // the throttle holds the model still while the machine is too hot: the stream simply stops for a while
      if (opts.holdAfter && !heldOnce && performance.now() - started > opts.holdAfter) {
        heldOnce = true;
        load = 0;
        emit({ type: 'notice', kind: 'warn', icon: 'thermo', held: true, message: `Holding the model still to cool down (${machine.cpu.toFixed(0)} °C, fans ${machine.fan} rpm).` });
        timer = setTimeout(() => { forcedHot = false; load = 0.36; next(); }, 9000);
        return;
      }
      const [kind, piece] = queue.shift();
      if (kind === 'reasoning') thought += piece; else got += piece;
      emit({ type: kind, piece });
      // about 27 tokens a second; a long reply works one second and rests two
      let wait = 28 + Math.random() * 22;
      if (long && (performance.now() - started) % 3000 > 1000) wait = 3000 - ((performance.now() - started) % 3000);
      timer = setTimeout(next, wait);
    };
    if (STILL) {
      // a picture of a reply half written
      const half = Math.floor(queue.length * (opts.fraction || 0.55));
      for (const [kind, piece] of queue.splice(0, half)) { if (kind === 'reasoning') thought += piece; else got += piece; emit({ type: kind, piece }); }
      if (opts.holdAfter) emit({ type: 'notice', kind: 'warn', icon: 'thermo', held: true, message: `Holding the model still to cool down (${machine.cpu.toFixed(0)} °C, fans ${machine.fan} rpm).` });
    } else {
      timer = setTimeout(next, firstToken);
    }
    return {
      stop() {
        if (stopped || !generating) return;
        stopped = true;
        clearTimeout(timer);
        finish('interrupted');
      },
    };
  }

  // ------------------------------------------------------------------ ask and code

  // One event at a time, as rlm.run's on_event and the model's text stream would bring them.
  function play(run, opts, emit) {
    let stopped = false, timer = 0, elapsed = 0, rested = 0;
    const turns = run.turns;
    const from = opts.from || 0;                 // turns already on the page when the screen opens
    for (let i = 0; i < from; i++) elapsed += turns[i].seconds;
    rested = elapsed * 0.66;
    const follow = (t) => { if (t) { machine.cpu = t.cpu; machine.watts = t.watts; } };
    follow(turns[Math.max(0, from - 1)]);
    generating = true;
    following = true;
    load = run.pace === 'fast' ? 1 : 0.36;
    const wait = (ms, fn) => { timer = setTimeout(() => { if (!stopped) fn(); }, STILL ? 0 : ms); };
    const raw = (t) => (t.says ? t.says + '\n\n' : '') + '```repl\n' + t.code + '\n```';

    const turn = (i) => {
      if (i >= turns.length) { done(); return; }
      const t = turns[i];
      if (t.limit) emit({ type: 'limit', stop: t.limit });
      else emit({ type: 'turn', turn: i + 1, of: run.maxTurns });
      const parts = pieces(raw(t));
      const perPiece = Math.min(26, Math.max(7, (t.seconds * 1000 / RUN_SPEED) / parts.length));
      const write = () => {
        if (stopped) return;
        if (!parts.length) { afterReply(); return; }
        const n = STILL ? parts.length : 2;
        emit({ type: 'text', piece: parts.splice(0, n).join('') });
        tick(perPiece * n / 1000);
        timer = setTimeout(write, perPiece * n);
      };
      const afterReply = () => {
        follow(t);
        emit({ type: 'reply', turn: i + 1, at_limit: !!t.limit, reply_tokens: t.tokens, wall_ms: t.seconds * 1000, read_tokens: t.read, reused_tokens: t.reused,
               watts: t.watts, cpu: t.cpu });
        const subs = t.subs ? t.subs.count : 0;
        const sub = (k) => {
          if (k >= subs) { output(); return; }
          emit({ type: 'sub', prompt_tokens: Math.round(t.subs.in / subs), reply_tokens: Math.round(t.subs.out / subs), wall_ms: t.subs.seconds * 1000 / subs });
          wait(420, () => sub(k + 1));
        };
        const output = () => {
          emit({ type: 'output', turn: i + 1, blocks: 1, told: false, text: t.out, more: t.more, tests: t.tests || null });
          wait(520, () => turn(i + 1));
        };
        wait(380, () => sub(0));
      };
      wait(260, write);
    };
    const tick = (seconds) => {
      elapsed += seconds * RUN_SPEED;
      rested = elapsed * 0.66;
      emit({ type: 'clock', seconds: elapsed, rested });
    };
    const done = (stop) => {
      generating = false;
      following = false;
      load = 0;
      emit({ type: 'result', result: stop ? { ...run.result, answer: null, stop, at_limit: false, seconds: Math.round(elapsed), applied: null, diff: '', tests: null } : run.result });
    };
    if (STILL) {
      const t = turns[from];
      if (t) {
        emit({ type: 'turn', turn: from + 1, of: run.maxTurns });
        const text = raw(t);
        emit({ type: 'text', piece: text.slice(0, Math.floor(text.length * 0.62)) });
        emit({ type: 'clock', seconds: elapsed + t.seconds * 0.6, rested: (elapsed + t.seconds * 0.6) * 0.66 });
      }
    } else {
      turn(from);
    }
    return { stop() { if (stopped) return; stopped = true; clearTimeout(timer); done('interrupted'); } };
  }

  // ------------------------------------------------------------------ smaller things the windows ask for

  function setAdapter(on, then) {
    model = 'reloading';
    setTimeout(() => { adapterOn = on; model = 'ready'; then(state()); }, STILL ? 0 : 1700);
  }
  function boxCheck(onCheck, then) {
    const checks = DATA.box.checks;
    let i = 0;
    const next = () => {
      if (i >= checks.length) { then(); return; }
      onCheck(i, checks[i++]);
      setTimeout(next, 150 + Math.random() * 220);
    };
    next();
  }
  function download(onProgress, then) {
    const total = 6.2;
    let got = 2.1;
    const timer = setInterval(() => {
      got = Math.min(total, got + 0.09 + Math.random() * 0.05);
      onProgress(got, total);
      if (got >= total) { clearInterval(timer); then(); }
    }, 140);
    return { stop() { clearInterval(timer); } };
  }

  // A setting changed in the window: here it only lasts until the page is closed.
  function set(section, key, value, then) {
    if (cfg[section] && key in cfg[section]) cfg[section][key] = value;
    if (section === 'chat' && key === 'keep_reading') Object.assign(cfg.reading, { keep: value }, value === 'on' ? null : { files: 0, bytes: 0 });
    if (then) then();
  }

  // The assistant's places, changed in the samples only. `then` gets nothing and what was made, or why it was not done.
  let made = 100;
  const sourcesOf = (scope) => (scope === 'general' ? DATA.projects.general.sources : (DATA.projects.list.find((p) => p.id === scope) || { sources: [] }).sources);
  function project(what, then) {
    const list = DATA.projects.list, p = list.find((x) => x.id === what.id);
    const name = String(what.name || '').trim().replace(/\s+/g, ' ');
    let got = {};
    if (what.do === 'create' || what.do === 'rename') {
      if (!name) { if (then) then('A project needs a name.'); return; }
      if (name.toLowerCase() === 'general' || list.some((x) => x !== p && x.name.toLowerCase() === name.toLowerCase())) { if (then) then(`There is a project called ${name} already.`); return; }
    }
    if (what.do === 'create') { got = { made: ++made }; list.push({ id: made, name, note: '', inGeneral: false, sources: [] }); list.sort((a, b) => a.name.localeCompare(b.name)); }
    else if (!p) { if (then) then('There is no such project.'); return; }
    else if (what.do === 'rename') p.name = name;
    else if (what.do === 'note') p.note = what.note;
    else if (what.do === 'general') p.inGeneral = !!what.on;
    else if (what.do === 'delete') list.splice(list.indexOf(p), 1);
    if (then) then(null, got);
  }
  // `what` is a path, a sample source, or nothing: then the next sample that is not attached yet.
  function attach(scope, what, then) {
    const sources = sourcesOf(scope);
    const samples = [...DATA.recentSources, { kind: 'folder', name: 'letters', path: '~/Documents/letters', files: 48, chars: 96210, leftOut: 2 }];
    const source = what && typeof what === 'object' ? what : samples.find((x) => (what ? x.path === what : !sources.some((y) => y.path === x.path)));
    if (!source) { if (then) then(what ? `Not found: ${what}.` : null, {}); return; }
    if (!sources.some((x) => x.path === source.path)) sources.push({ ...source, id: ++made, missing: false });
    if (then) then(null, {});
  }
  function detach(scope, id, then) {
    const sources = sourcesOf(scope), at = sources.findIndex((x) => x.id === id);
    if (at >= 0) sources.splice(at, 1);
    if (then) then(null, {});
  }

  return {
    LIVE: false, STILL, RUN_SPEED, state, live, send, play, open, fresh, erase, eraseOne, archive, rename, older, search, setAdapter, boxCheck, download, set,
    project, attach, detach, attachChosen: (scope, kind, then) => attach(scope, null, then),
    now: () => new Date(clock()),
    unload: (then) => { model = 'asleep'; if (then) then(); },
    load: (then) => { model = 'ready'; if (then) then(); },
    quit: (then) => { if (then) then(); },
    reveal: () => {},
    setAbliterated: (on, then) => { if (then) then(state()); },      // the samples have one model
    // what the app asks bonsai for and the prototype has in its samples already
    run: (mode, id, then) => then((mode === 'ask' ? DATA.asks : DATA.codeRuns).find((r) => r.id === id) || null),
    choose: (kind, mode, then) => then((mode === 'ask' ? DATA.recentSources : DATA.recentProjects)[0]),
    refreshBox: () => Promise.resolve(),
    going: null,
    get model() { return model; }, set model(v) { model = v; },
    get adapterOn() { return adapterOn; },
    set hot(v) { forcedHot = v; if (v) { machine.cpu = 78.4; machine.fan = 2540; machine.watts = 11; } },
    set idle(v) { if (v) { machine.cpu = 47.5; machine.watts = 9.2; machine.fan = 0; load = 0; generating = false; following = false; } },
    machine,
  };
})();
