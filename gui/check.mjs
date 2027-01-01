#!/usr/bin/env node
// Drives the design prototype in a real, headless Chrome and checks that it still works: every
// screen opens, a message is sent and a reply stopped, the window is trimmed, a question and a
// change run to their ends, the sheets open, and the first start goes through its two pages.
// Saves a few pictures to look at. No packages needed: Node 22 or newer and Google Chrome.
// It serves this folder itself, on a free port of this machine only.
//
//   node gui/check.mjs [folder for the pictures]
//
// The prototype has no model behind it, so this checks the window and not bonsai. It takes about
// three minutes; most of that is the sample replies and the two sample runs being played.

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(fileURLToPath(import.meta.url));
const shots = process.argv[2] || join(tmpdir(), 'bonsai-gui-shots');
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
mkdirSync(shots, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const problems = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok });
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`);
};

// ---- this folder, served to this machine only
const TYPES = { '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml' };
const server = createServer((req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://localhost').pathname));
  const file = join(ROOT, path === sep ? 'index.html' : path);
  if (!file.startsWith(ROOT + sep) || !TYPES[extname(file)] || !existsSync(file)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'Content-Type': TYPES[extname(file)], 'Cache-Control': 'no-store' }).end(readFileSync(file));
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const BASE = `http://127.0.0.1:${server.address().port}/`;

// ---- Chrome with its own empty profile, so the real one is untouched. A page nobody looks at has
// its timers slowed down, which would stretch every sample reply: that is switched off.
const profile = mkdtempSync(join(tmpdir(), 'bonsai-gui-chrome-'));
const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
  '--hide-scrollbars', '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows', '--window-size=1340,900', 'about:blank',
], { stdio: 'ignore' });
let port;
for (let i = 0; i < 100 && !port; i++) {
  const f = join(profile, 'DevToolsActivePort');
  if (existsSync(f)) port = readFileSync(f, 'utf8').split('\n')[0].trim();
  else await sleep(100);
}
if (!port) { console.error('Chrome did not start'); server.close(); process.exit(2); }
const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });

let nextId = 1;
const waiting = new Map();
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && waiting.has(msg.id)) {
    const { resolve, reject } = waiting.get(msg.id);
    waiting.delete(msg.id);
    msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
  } else if (msg.method === 'Runtime.exceptionThrown') {
    problems.push('exception: ' + (msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text).slice(0, 400));
  } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
    problems.push('console.error: ' + msg.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 300));
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
// `page` runs a line of script in the page and gives back what it returns
const page = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const waitFor = async (expression, what, timeout = 30000) => {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await page(expression)) return true;
    await sleep(120);
  }
  check(`waited for: ${what}`, false, `not true after ${timeout / 1000} s`);
  return false;
};
const picture = async (name) => {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(shots, name + '.png'), Buffer.from(data, 'base64'));
};
const press = async (key, code) => {
  const k = { key, code: key, windowsVirtualKeyCode: code, nativeVirtualKeyCode: code };
  await send('Input.dispatchKeyEvent', { type: 'keyDown', ...k });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', ...k });
};
const go = (screen) => page(`bonsaiPrototype.go(${JSON.stringify(screen)})`);
// a press of the right button on the conversation in the list whose line holds these words
const rightClick = async (words) => {
  const at = await page(`(() => { const n = [...document.querySelectorAll('.side-list .side-item')].find((x) => x.textContent.includes(${JSON.stringify(words)})); if (!n) return null; const r = n.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
  if (!at) throw new Error(`no conversation in the list says: ${words}`);
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: at.x, y: at.y, button: 'right', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: at.x, y: at.y, button: 'right', clickCount: 1 });
  await sleep(150);
};
const listed = `document.querySelectorAll('.side-list .side-item').length`;
const sendIs = (label) => `document.querySelector('.send').getAttribute('aria-label') === '${label}'`;
const lastReceipt = `[...document.querySelectorAll('.msg.assistant .receipt')].pop().textContent`;

try {
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1340, height: 900, deviceScaleFactor: 1, mobile: false });
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
  await send('Page.navigate', { url: BASE });
  await sleep(900);

  console.log('== every screen opens ==');
  const screens = await page('bonsaiPrototype.screens');
  for (const s of screens) {
    const before = problems.length;
    await go(s);
    await sleep(160);
    if (problems.length > before) check(`screen ${s}`, false, problems.slice(before).join(' | '));
  }
  check(`${screens.length} screens opened`, true);
  await go('chat');
  check('nothing overflows the window sideways', await page(`[...document.querySelectorAll('#window .main, #window .sidebar, #window .inspector')].every((n) => n.scrollWidth <= n.clientWidth + 1)`));
  await picture('chat');

  console.log('== chat: a message, a reply, the numbers ==');
  const before = await page(`document.querySelectorAll('.msg').length`);
  await page(`document.querySelector('.composer textarea').focus()`);
  await send('Input.insertText', { text: 'And how do I run only one of those tests?' });
  await press('Enter', 13);
  await waitFor(sendIs('Stop'), 'the send button becomes Stop', 4000);
  check('the status says it is writing', /Writing|Thinking/.test(await page(`document.querySelector('.model-state .what').textContent`)));
  await waitFor(`!!document.querySelector('.wmeter .segm.live')`, 'the meter grows a block for the reply', 6000);
  await sleep(1200);
  await picture('chat-writing');
  await waitFor(sendIs('Send'), 'the reply finishes', 40000);
  check('two messages were added', (await page(`document.querySelectorAll('.msg').length`)) === before + 2);
  check('the reply has its line of numbers', /read \d+ tokens/.test(await page(lastReceipt)));
  check('the window figure went up', (await page(`document.querySelector('.figure').firstChild.textContent`)) !== '1,724', await page(`document.querySelector('.figure').textContent`));

  console.log('== chat: stopping a reply ==');
  await page(`document.querySelector('.composer textarea').focus()`);
  await send('Input.insertText', { text: 'again' });
  await press('Enter', 13);
  await sleep(900);
  await page(`document.querySelector('.send').click()`);
  await waitFor(sendIs('Send'), 'the reply stops', 5000);
  check('the stopped reply is marked', (await page(lastReceipt)).includes('stopped'));

  console.log('== chat: a trim ==');
  await go('chat-trim');
  const inBefore = await page(`document.querySelectorAll('.zone.inside .msg').length`);
  check('the composer is filled in', (await page(`document.querySelector('.composer textarea').value`)).length > 10);
  await page(`document.querySelector('.send').click()`);
  await waitFor(`${sendIs('Send')} && !document.querySelector('.segm.leaving')`, 'the reply and the trim finish', 40000);
  await sleep(900);
  const inAfter = await page(`document.querySelectorAll('.zone.inside .msg').length`);
  check('messages left the window', inAfter < inBefore, `${inBefore} in the window before, ${inAfter} after`);
  check('the notice says so', /left the model.s window/.test(await page(`document.querySelector('.notice').textContent`)));
  check('the window is at or under the low mark', Number((await page(`document.querySelector('.figure').firstChild.textContent`)).replace(',', '')) <= 1500, await page(`document.querySelector('.figure').textContent`));
  await picture('chat-trimmed');

  console.log('== chat: think first, long reply, search, a new conversation ==');
  await go('chat');
  await page(`document.querySelectorAll('.toggle')[0].click()`);
  check('Think first switches on', await page(`document.querySelectorAll('.toggle')[0].getAttribute('aria-pressed') === 'true'`));
  await page(`document.querySelectorAll('.toggle')[1].click()`);
  check('Long reply switches Think first off', await page(`document.querySelectorAll('.toggle')[0].getAttribute('aria-pressed') === 'false' && document.querySelectorAll('.toggle')[1].getAttribute('aria-pressed') === 'true'`));
  await page(`(() => { const i = document.querySelector('.side-search input'); i.value = 'tetris'; i.dispatchEvent(new Event('input')); })()`);
  check('search finds the Tetris conversation', await page(`document.querySelectorAll('.side-list .side-item').length >= 1 && /Tetris/i.test(document.querySelector('.side-list').textContent)`));
  await page(`document.querySelector('.side-list .side-item').click()`);
  check('a result opens its conversation', /Tetris/.test(await page(`document.querySelector('.toolbar h1').textContent`)));
  await page(`document.querySelector('.side-new').click()`);
  check('a new conversation is empty and shows the tree', await page(`!!document.querySelector('.empty .bits')`));

  console.log('== chat: one conversation is deleted ==');
  await go('chat');
  check('the sidebar holds its parts and no stray word', await page(`[...document.getElementById('sidebar').childNodes].every((n) => n.nodeType === 1)`), await page(`[...document.getElementById('sidebar').childNodes].filter((n) => n.nodeType !== 1).map((n) => n.textContent).join('|')`));
  check('under the list there are three buttons, and no words: the model\'s state is said in the details', await page(`[...document.querySelectorAll('.side-foot button')].filter((b) => !b.hidden).length === 3 && ![...document.querySelectorAll('.side-foot button')].filter((b) => !b.hidden).some((b) => b.textContent.trim()) && document.querySelector('.model-state .what').textContent === 'Ready'`), await page(`document.querySelector('.side-foot').textContent + '|' + (document.querySelector('.model-state') || {}).textContent`));
  const had = await page(listed), title = await page(`document.querySelector('.toolbar h1').textContent`);
  await rightClick('three tips');
  check('the right button opens a menu on the conversation, inside the window', await page(`(() => { const m = document.querySelector('#window > .menu'); if (!m) return false; const a = m.getBoundingClientRect(), w = document.getElementById('window').getBoundingClientRect(); return /Move to archive.*Delete/.test(m.textContent) && a.left >= w.left && a.right <= w.right && a.bottom <= w.bottom && /three tips/.test(document.querySelector('.side-item.picked').textContent); })()`));
  await picture('chat-menu');
  await press('Escape', 27);
  check('Escape closes the menu and nothing is asked', await page(`!document.querySelector('.menu') && !document.querySelector('.dialog') && !document.querySelector('.side-item.picked')`));
  await rightClick('three tips');
  await page(`document.querySelector('.menu button.danger').click()`);
  check('Delete asks first, names the conversation, and offers the archive instead', await page(`!document.querySelector('.menu') && /three tips/.test(document.querySelector('.dialog').textContent) && /cannot be undone/.test(document.querySelector('.dialog').textContent) && [...document.querySelectorAll('.dialog .btn')].map((b) => b.textContent).join('|') === 'Cancel|Move to archive|Delete for good'`), await page(`[...document.querySelectorAll('.dialog .btn')].map((b) => b.textContent).join('|')`));
  await page(`document.querySelector('.dialog .btn:not(.danger)').click()`);
  check('Cancel keeps it', await page(`!document.querySelector('.dialog')`) && (await page(listed)) === had);
  await rightClick('three tips');
  await page(`document.querySelector('.menu button.danger').click()`);
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  check('that conversation is gone, and the one that is open stays', (await page(listed)) === had - 1 && !/three tips/.test(await page(`document.querySelector('.side-list').textContent`)) && (await page(`document.querySelector('.toolbar h1').textContent`)) === title && !(await page(`!!document.querySelector('.dialog')`)), `${await page(listed)} of ${had} listed`);
  await page(`(() => { const e = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 60, clientY: 300 }); document.querySelector('.side-item[aria-current="true"]').dispatchEvent(e); })()`);
  await page(`document.querySelector('.menu button.danger').click()`);
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  check('deleting the one that is open leaves a new, empty conversation', await page(`!!document.querySelector('.empty .bits') && !document.querySelector('.dialog')`) && !(await page(`document.querySelector('.side-list').textContent`)).includes(title.slice(0, 20)));

  console.log('== chat: older conversations, and the archive ==');
  await go('chat');
  const shownAtFirst = await page(listed);
  check('the archive is not offered while nothing is in it', await page(`document.querySelector('.foot-archive').hidden`));
  check('the older conversations are offered', /Show older · 28 more/.test(await page(`(document.querySelector('button.side-more') || {}).textContent || ''`)));
  await page(`document.querySelector('button.side-more').click()`);
  check('and they are listed, down to the last', (await page(listed)) === shownAtFirst + 28 && !(await page(`!!document.querySelector('button.side-more')`)), `${await page(listed)} listed`);
  await go('chat');
  await rightClick('mutex');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Rename')).click()`);
  await sleep(60);
  check('Rename puts a field in the conversation\'s place, with its name in it', await page(`document.activeElement === document.querySelector('.side-rename') && /mutex/.test(document.querySelector('.side-rename').value)`) && (await page(listed)) === shownAtFirst - 1);
  await page(`(() => { const i = document.querySelector('.side-rename'); i.value = 'Mutex, briefly'; i.dispatchEvent(new Event('input')); })()`);
  await press('Enter', 13);
  check('Enter keeps the name', !(await page(`!!document.querySelector('.side-rename')`)) && (await page(listed)) === shownAtFirst && /Mutex, briefly/.test(await page(`document.querySelector('.side-list').textContent`)) && !/what is a mutex/.test(await page(`document.querySelector('.side-list').textContent`)));
  await page(`[...document.querySelectorAll('.side-list .side-item')].find((n) => /Mutex, briefly/.test(n.textContent)).click()`);
  check('the conversation goes by that name when it is open, and its messages are as they were', (await page(`document.querySelector('.toolbar h1').textContent`)) === 'Mutex, briefly' && /what is a mutex/.test(await page(`document.querySelector('.msg.user').textContent`)));
  await rightClick('Mutex, briefly');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Rename')).click()`);
  await sleep(60);
  await press('Escape', 27);
  check('Escape leaves the name as it was', !(await page(`!!document.querySelector('.side-rename')`)) && /Mutex, briefly/.test(await page(`document.querySelector('.side-list').textContent`)));
  await rightClick('Mutex, briefly');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Rename')).click()`);
  await sleep(60);
  await page(`(() => { const i = document.querySelector('.side-rename'); i.value = ''; i.dispatchEvent(new Event('input')); })()`);
  await press('Enter', 13);
  check('an empty name gives the first message back', /what is a mutex/.test(await page(`document.querySelector('.side-list').textContent`)) && /what is a mutex/.test(await page(`document.querySelector('.toolbar h1').textContent`)));
  await go('chat');
  await rightClick('Docker build');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Move to archive')).click()`);
  check('a conversation moved to the archive leaves the list at once, and the archive is offered', (await page(listed)) === shownAtFirst - 1 && !/Docker build/.test(await page(`document.querySelector('.side-list').textContent`)) && /Archive\s*1/.test(await page(`document.querySelector('.foot-archive').hidden ? '' : document.querySelector('.foot-archive').textContent`)));
  await rightClick('three tips');
  await page(`document.querySelector('.menu button.danger').click()`);
  await page(`[...document.querySelectorAll('.dialog .btn')].find((b) => b.textContent === 'Move to archive').click()`);
  check('the question before a delete can send it to the archive instead', !(await page(`!!document.querySelector('.dialog')`)) && (await page(listed)) === shownAtFirst - 2 && /Archive\s*2/.test(await page(`document.querySelector('.foot-archive').textContent`)));
  await page(`(() => { const i = document.querySelector('.side-search input'); i.value = 'pip install'; i.dispatchEvent(new Event('input')); })()`);
  check('a search still finds what is in the archive, and says where it is', /archived/.test(await page(`document.querySelector('.side-list').textContent`)), await page(`document.querySelector('.side-list').textContent.slice(0, 120)`));
  await page(`(() => { const i = document.querySelector('.side-search input'); i.value = ''; i.dispatchEvent(new Event('input')); })()`);
  await page(`document.querySelector('.foot-archive').click()`);
  check('the archive lists the two, and nothing else', (await page(`document.querySelectorAll('.side-list .side-item:not(.back)').length`)) === 2 && /Archive/.test(await page(`document.querySelector('.side-list .side-label').textContent`)) && await page(`document.querySelector('.foot-archive').getAttribute('aria-pressed') === 'true'`));
  await picture('chat-archive');
  await page(`[...document.querySelectorAll('.side-list .side-item')].find((n) => /Docker build/.test(n.textContent)).click()`);
  check('one opened from the archive says where it is', /Docker build/.test(await page(`document.querySelector('.toolbar h1').textContent`)) && /in the archive/.test(await page(`document.querySelector('.toolbar .meta').textContent`)));
  await rightClick('Docker build');
  check('there it can be moved back, or deleted', await page(`[...document.querySelectorAll('.menu button')].map((b) => b.textContent).join('|') === 'Rename|Move back to the list|Delete…'`), await page(`[...document.querySelectorAll('.menu button')].map((b) => b.textContent).join('|')`));
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Move back')).click()`);
  check('moved back, it leaves the archive, and stays open', (await page(`document.querySelectorAll('.side-list .side-item:not(.back)').length`)) === 1 && !/in the archive/.test(await page(`document.querySelector('.toolbar .meta').textContent`)) && /Docker build/.test(await page(`document.querySelector('.toolbar h1').textContent`)));
  await rightClick('three tips');
  await page(`document.querySelector('.menu button.danger').click()`);
  check('one in the archive is deleted without the archive being offered again', await page(`[...document.querySelectorAll('.dialog .btn')].map((b) => b.textContent).join('|') === 'Cancel|Delete for good'`));
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  check('then the archive is empty, and says so', /Nothing is in the archive/.test(await page(`document.querySelector('.side-list').textContent`)));
  await page(`document.querySelector('.side-item.back').click()`);
  check('back in the list, the one that was moved back is there in its place', (await page(listed)) === shownAtFirst - 1 && /Docker build/.test(await page(`document.querySelector('.side-list').textContent`)) && await page(`document.querySelector('.foot-archive').hidden`));

  console.log('== the assistant: from the form to an answer ==');
  await go('ask-new');
  check('Ask is held back until there is a file and a question', await page(`document.querySelector('.runform .btn.primary').disabled`));
  await page(`document.querySelector('.recent button').click()`);
  await page(`(() => { const t = document.querySelector('.runform textarea'); t.value = 'What is the largest request body the page accepts?'; t.dispatchEvent(new Event('input')); })()`);
  check('then it is offered', await page(`!document.querySelector('.runform .btn.primary').disabled`));
  await page(`document.querySelector('.runform .btn.primary').click()`);
  await waitFor(`!!document.querySelector('.progress')`, 'the run starts', 4000);
  await sleep(2500);
  await picture('assistant-running');
  check('chat waits while the run is going', await page(`(() => { document.querySelectorAll('.modes button')[0].click(); const held = document.querySelector('.composer textarea').disabled && /at work/.test(document.querySelector('.notice').textContent); document.querySelectorAll('.modes button')[1].click(); return held; })()`));
  await waitFor(`!!document.querySelector('.answer')`, 'the run ends with an answer', 60000);
  check('the answer is shown', (await page(`document.querySelector('.answer .text').textContent`)) === '2097152');
  check('all six turns are listed', (await page(`document.querySelectorAll('.turn').length`)) === 6);
  check('the sidebar lists the new run first', /answered/.test(await page(`document.querySelector('.side-list .side-item').textContent`)));
  await picture('assistant-answered');

  console.log('== the assistant: stopping a run ==');
  await go('ask-running');
  await sleep(1500);
  await page(`document.querySelector('.progress .btn').click()`);
  await waitFor(`!!document.querySelector('.answer.none')`, 'the run stops', 4000);
  check('a stopped run says so', /Stopped/.test(await page(`document.querySelector('.answer.none .text').textContent`)));

  console.log('== the assistant: General and projects ==');
  const places = () => page(`[...document.querySelectorAll('.places .place')].map((n) => n.textContent).join('|')`);
  const attached = () => page(`document.querySelectorAll('.runform .drop:not(.empty-drop)').length`);
  await go('ask-new');
  check('General and the two projects are offered, and a way to make another', (await places()) === 'General|Flat|Tax 2025|New project', await places());
  check('General lists the projects, each with the switch that lets General read it', await page(`document.querySelectorAll('.read-row').length === 2 && document.querySelectorAll('.read-row input')[0].checked && !document.querySelectorAll('.read-row input')[1].checked`));
  check('with nothing of its own attached, General still has the project that is switched on to read', (await attached()) === 0 && await page(`!!document.querySelector('.recent button')`));
  await picture('assistant-general');
  await page(`document.querySelectorAll('.places .place')[2].click()`);
  check('a project opens with what is attached to it and with its note', await page(`document.querySelector('.runform h2').textContent === 'Tax 2025' && /euros/.test(document.getElementById('project-note').value)`) && (await attached()) === 3);
  check('what was attached and is gone is said to be', /Not there any more/.test(await page(`document.querySelector('.drop.gone').textContent`)));
  check('the list shows that project\'s questions only', /No question has been asked in this project yet/.test(await page(`document.querySelector('.side-list').textContent`)));
  await picture('assistant-project');
  await page(`document.querySelector('.drop.gone .btn').click()`);
  check('an attachment can be taken away', (await attached()) === 2);
  await page(`document.querySelector('.place-acts input').click()`);
  check('a project switched on for General is marked in the list', await page(`!!document.querySelectorAll('.places .place')[2].querySelector('.in-general')`));
  await page(`document.querySelector('.place.new').click()`);
  await page(`(() => { const i = document.querySelector('.places .place-name'); i.value = 'tax 2025'; i.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); })()`);
  check('a name that is taken is refused in words', /already/.test(await page(`(document.querySelector('.place-error') || {}).textContent || ''`)));
  await page(`(() => { const i = document.querySelector('.places .place-name'); i.value = 'Izmir trip'; i.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })); })()`);
  check('a new project is made and opened: nothing attached, not read in General, nothing to ask about yet',
    await page(`document.querySelector('.runform h2').textContent === 'Izmir trip' && !document.querySelector('.place-acts input').checked && document.querySelector('.runform .btn.primary').disabled`) && (await attached()) === 0, await places());
  await page(`document.querySelector('.runform .drop.empty-drop').click()`);
  await page(`(() => { const t = document.querySelector('.runform textarea:not(#project-note)'); t.value = 'When do I fly?'; t.dispatchEvent(new Event('input')); })()`);
  check('with something attached and a question, it can be asked', (await attached()) === 1 && await page(`!document.querySelector('.runform .btn.primary').disabled`));
  await page(`document.querySelector('.runform .btn.primary').click()`);
  await waitFor(`!!document.querySelector('.progress')`, 'the question in the project starts', 4000);
  check('the run is listed in its project', /When do I fly/.test(await page(`document.querySelector('.side-list .side-item').textContent`)) && /Izmir trip/.test(await page(`document.querySelector('.run').textContent`)));
  await page(`document.querySelector('.progress .btn').click()`);
  await waitFor(`!!document.querySelector('.answer.none')`, 'and stops', 4000);
  await page(`document.querySelectorAll('.places .place')[0].click()`);
  check('and not under General', !/When do I fly/.test(await page(`document.querySelector('.side-list').textContent`)) && /Ask your assistant/.test(await page(`document.querySelector('.runform h2').textContent`)));
  await page(`[...document.querySelectorAll('.places .place')].find((n) => n.textContent === 'Izmir trip').click()`);
  await page(`document.querySelector('.side-new').click()`);
  await page(`[...document.querySelectorAll('.place-acts .btn')].find((n) => n.textContent === 'Delete project').click()`);
  await page(`document.querySelector('.place-acts .btn.danger').click()`);
  check('a project is deleted after being asked once more, and its question moves to General', (await places()) === 'General|Flat|Tax 2025|New project' && /When do I fly/.test(await page(`document.querySelector('.side-list').textContent`)), await places());

  console.log('== code: a run, the diff, writing it ==');
  await go('code-running');
  await waitFor(`!!document.querySelector('.review-card')`, 'the run ends with changes to review', 60000);
  check('two files are listed', (await page(`document.querySelectorAll('.diff-files button').length`)) === 2);
  await page(`document.querySelectorAll('.diff-files button')[1].click()`);
  check('choosing a file shows its diff', /test_duration/.test(await page(`document.querySelector('.diff-file-head').textContent`)));
  check('added lines are marked with a plus as well as a colour', (await page(`document.querySelectorAll('.diff-table .sg.add').length`)) === 9);
  await picture('code-review');
  await page(`document.querySelector('.review-foot .btn.primary').click()`);
  check('writing the changes is confirmed in place', /Written to/.test(await page(`document.querySelector('.review-foot').textContent`)));
  check('the sidebar marks it written', /written/.test(await page(`document.querySelector('.side-list .side-item').textContent`)));

  console.log('== settings and the box ==');
  await go('chat');
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="Settings"]').click()`);
  check('settings open', await page(`!!document.querySelector('.sheet')`));
  const tabs = await page(`document.querySelectorAll('.sheet-nav button').length`);
  for (let n = 0; n < tabs; n++) await page(`document.querySelectorAll('.sheet-nav button')[${n}].click()`);
  await press('Escape', 27);
  check('Escape closes them', await page(`!document.querySelector('.sheet')`));
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="The box"]').click()`);
  await page(`document.querySelector('.sheet-head .btn').click()`);
  await waitFor(`/18 of 18 held/.test(document.querySelector('.box-hero .big').textContent)`, 'the box check runs to the end', 15000);
  await press('Escape', 27);

  console.log('== the first start: what it runs on, then what it is for ==');
  await go('first-run');
  check('the tree and the name stand side by side', await page(`(() => { const l = document.querySelector('.boot .lockup'); const a = l.querySelector('.bits').getBoundingClientRect(), b = l.querySelector('.wordmark').getBoundingClientRect(); return b.left > a.right && Math.abs((a.top + a.bottom) / 2 - (b.top + b.bottom) / 2) < 3; })()`));
  const rows = await page(`[...document.querySelectorAll('.boot .need b')].map((n) => n.textContent).join(', ')`);
  check('it asks for the model and the inference engine, and for nothing else', rows === 'The model, The inference engine' && !/Docker/.test(await page(`document.querySelector('.boot').textContent`)), rows);
  check('Continue waits for the model, with nothing written under it', await page(`(() => { const b = document.querySelector('.boot .start .btn'); return b.disabled && b.textContent === 'Continue' && !document.querySelector('.boot .start .note').textContent.trim(); })()`));
  const top = await page(`Math.round(document.querySelector('.boot .start .btn').getBoundingClientRect().top)`);
  await page(`document.querySelector('.need .btn').click()`);
  await waitFor(`!document.querySelector('.boot .start .btn').disabled`, 'the download finishes', 20000);
  check('the line about nothing leaving comes under the button, and nothing moves', await page(`(() => { const b = document.querySelector('.boot .start .btn').getBoundingClientRect(), n = document.querySelector('.boot .start .note'); return /nothing leaves this Mac/.test(n.textContent) && n.getBoundingClientRect().top >= b.bottom && Math.round(b.top) === ${top}; })()`));
  await picture('first-start');
  await page(`document.querySelector('.boot .start .btn').click()`);
  check('then it asks what bonsai will be used for', /What will you use bonsai for/.test(await page(`document.querySelector('.boot h2').textContent`)));
  check('three uses are offered, chat chosen', await page(`document.querySelectorAll('.use').length === 3 && document.querySelectorAll('.use.on').length === 1`));
  check('Docker stands with the coding agent and not with chat', /Docker/.test(await page(`document.querySelectorAll('.use')[2].textContent`)) && !/Docker/.test(await page(`document.querySelectorAll('.use')[0].textContent`)));
  await picture('first-start-uses');
  await page(`document.querySelectorAll('.use input')[0].click()`);
  check('with none chosen it cannot start', await page(`document.querySelector('.boot .start .btn.primary').disabled && /at least one/.test(document.querySelector('.boot .start .note').textContent)`));
  await page(`document.querySelectorAll('.use input')[2].click()`);
  await page(`document.querySelector('.boot .start .btn.primary').click()`);
  await waitFor(`!document.querySelector('.boot')`, 'loading gives way to the app', 12000);
  check('the app opens on the one use chosen, with no switch', await page(`!document.querySelector('.modes') && /New task/.test(document.querySelector('.side-new').textContent)`));
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="Settings"]').click()`);
  await page(`document.querySelectorAll('.sheet-nav button')[0].click()`);
  check('Settings can change it later, and the last use cannot be switched off', await page(`document.querySelectorAll('.sheet .setting input')[2].disabled && !document.querySelectorAll('.sheet .setting input')[0].disabled`));
  await page(`document.querySelectorAll('.sheet .setting input')[0].click()`);
  check('switching chat on brings the switch back', await page(`document.querySelectorAll('.modes button').length === 2`));
  await press('Escape', 27);

  console.log('== a narrow window ==');
  await send('Emulation.setDeviceMetricsOverride', { width: 860, height: 700, deviceScaleFactor: 1, mobile: false });
  await go('chat');
  // The window hears of its new size when the next frame is drawn, and a page nobody looks at draws
  // none until it is asked to: a picture asks.
  await picture('narrow');
  if (await waitFor(`document.getElementById('inspector').dataset.open === 'false'`, 'the details step aside', 5000)) check('the details step aside', true);
  check('nothing overflows the page', await page(`document.documentElement.scrollWidth <= window.innerWidth`));
  await picture('narrow');
} catch (e) {
  check('the run completed', false, e.message);
} finally {
  check('no errors on the page', problems.length === 0, [...new Set(problems)].slice(0, 6).join(' | '));
  ws.close();
  chrome.kill();
  server.close();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${failed.length ? 'FAILED: ' + failed.map((r) => r.name).join('; ') : 'ALL CHECKS PASSED'}  (pictures in ${shots})`);
process.exit(failed.length ? 1 : 0);
