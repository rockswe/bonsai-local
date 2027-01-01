#!/usr/bin/env node
// Drives the app's window, as bonsai serves it, in a real, headless Chrome and checks that it works:
// the first start, chat (a reply, thinking, stopping, a trim, a reload, search, the adapter, unloading,
// what the model has read kept on disk),
// the settings, a question for the assistant, a change by the coding agent and writing it, the box's
// sheet, erase and shut down. Saves a few pictures to look at. No packages: Node 22+ and Google Chrome.
//
//   node gui/live-check.mjs [folder for the pictures]
//
// What is checked is the window and bonsai's own server behind it (bonsai/web.py, runs.py, the store,
// the session). The model and the box are stand-ins, started by this script: measure/standin.py, which
// says what it replaces. So this needs no model, no Docker, and nothing of your own data: it works on
// a data folder of its own that is removed afterwards. It takes about a minute and a half.
//
// The prototype, the same window on sample data, has its own check: node gui/check.mjs

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const shots = process.argv[2] || join(tmpdir(), 'bonsai-window-shots');
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
mkdirSync(shots, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const problems = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok });
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${String(detail).replace(/\s+/g, ' ').slice(0, 200)})` : ''}`);
};

// ---- a small project to ask about and to change, in a folder of its own
const work = mkdtempSync(join(tmpdir(), 'bonsai-window-check-'));
const project = join(work, 'calc');
mkdirSync(join(project, 'tests'), { recursive: true });
writeFileSync(join(project, 'README.md'), '# calc\nA small project for the window\'s check.\n');
writeFileSync(join(project, 'calc.py'), 'def add(a, b):\n    return a + b\n');
writeFileSync(join(project, 'tests', 'test_calc.py'), 'from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n');

// ---- bonsai with the stand-ins, on a data folder of its own and with a small window, so that a trim comes soon
const home = join(work, 'home');
const bonsai = spawn('python3', [join(ROOT, 'measure', 'standin.py'), '--home', home, '--speed', '110', '--window', '460', '230'], { stdio: ['ignore', 'pipe', 'inherit'] });
let exited = false;
bonsai.on('exit', () => { exited = true; });
const BASE = await new Promise((resolve, reject) => {
  let said = '';
  bonsai.stdout.on('data', (d) => { said += d; const m = /running at (http:\S+)/.exec(said); if (m) resolve(m[1]); });
  bonsai.on('exit', () => reject(new Error('measure/standin.py ended before it was serving')));
  setTimeout(() => reject(new Error('measure/standin.py did not start within 20 s')), 20000);
});

// ---- Chrome with its own empty profile, so the real one is untouched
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
if (!port) { console.error('Chrome did not start'); bonsai.kill(); process.exit(2); }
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
  } else if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') {
    // a request that bonsai refuses on purpose (a wrong path, a value out of range) is logged by Chrome as a failed
    // resource; a broken rule of the page's content policy is what matters here
    if (!/Failed to load resource/.test(msg.params.entry.text)) problems.push('log: ' + msg.params.entry.text.slice(0, 300));
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const page = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const waitFor = async (expression, what, timeout = 20000) => {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await page(expression)) return true;
    await sleep(100);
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
  await send('Input.dispatchKeyEvent', { type: 'keyDown', ...k, ...(key === 'Enter' ? { text: '\r' } : {}) });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', ...k });
};
const open = async () => { await send('Page.navigate', { url: BASE }); await waitFor(`!!window.bonsai && !!document.querySelector('#sidebar .titlebar')`, 'the window is drawn', 15000); };
const sendIs = (label) => `document.querySelector('.send').getAttribute('aria-label') === '${label}'`;
const lastReply = `[...document.querySelectorAll('.msg.assistant')].pop()`;
const mode = async (name) => { await page(`[...document.querySelectorAll('.modes button')].find((n) => n.textContent.includes('${name}')).click()`); await sleep(250); };
const say = async (text) => {
  const before = await page(`document.querySelectorAll('.msg.assistant .receipt .act').length`);
  await page(`document.querySelector('.composer textarea').focus()`);
  await send('Input.insertText', { text });
  await press('Enter', 13);
  await waitFor(sendIs('Stop'), `a reply starts: ${text.slice(0, 24)}`, 8000);
  await waitFor(`${sendIs('Send')} && document.querySelectorAll('.msg.assistant .receipt .act').length > ${before}`, `the reply finishes: ${text.slice(0, 24)}`, 40000);
};
const status = () => page(`document.querySelector('.model-state .what').textContent`);
// a press of the right button on the conversation in the list whose line holds these words
const rightClick = async (words) => {
  const at = await page(`(() => { const n = [...document.querySelectorAll('.side-list .side-item')].find((x) => x.textContent.includes(${JSON.stringify(words)})); if (!n) return null; const r = n.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
  if (!at) throw new Error(`no conversation in the list says: ${words}`);
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: at.x, y: at.y, button: 'right', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: at.x, y: at.y, button: 'right', clickCount: 1 });
  await sleep(150);
};
const listed = `document.querySelectorAll('.side-list .side-item').length`;
const typePath = async (path) => {
  await page(`(() => { const i = document.querySelector('.pathfield'); i.focus(); i.select(); })()`);
  await send('Input.insertText', { text: path });
  await press('Enter', 13);
};
const ask = async (question) => {
  await page(`document.querySelector('.runform textarea:not(#project-note)').focus()`);      // a project has a second box, for its note
  await send('Input.insertText', { text: question });
  await page(`document.querySelector('.runform .go .btn.primary').click()`);
};
const api = (path) => page(`fetch('${path}', { headers: { 'X-Bonsai-Token': JSON.parse(document.getElementById('start').textContent).token } }).then((r) => r.json())`);

try {
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1340, height: 900, deviceScaleFactor: 1, mobile: false });
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
  await open();

  console.log('== the first start ==');
  check('it is the app, not the prototype: no review bar, and the window fills the page', await page(`Sim.LIVE && document.getElementById('review').dataset.hidden === 'true' && document.getElementById('stage').dataset.frame === 'off' && document.title === 'bonsai'`));
  check('nothing of the samples is loaded', await page(`![...document.scripts].some((s) => /data\\.js|sim\\.js/.test(s.src))`));
  check('it asks what bonsai will be used for, with chat chosen', await page(`/What will you use bonsai for/.test(document.querySelector('.boot h2').textContent) && document.querySelectorAll('.use').length === 3 && document.querySelectorAll('.use.on').length === 1`));
  await picture('1-first-start');
  await page(`document.querySelectorAll('.use input')[1].click()`);
  await page(`document.querySelectorAll('.use input')[2].click()`);
  await page(`document.querySelector('.boot .start .btn.primary').click()`);
  await waitFor(`!document.querySelector('.boot')`, 'the app opens once the model is loaded', 15000);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Ready'`, 'the model is ready', 15000);
  check('the three uses are offered', (await page(`[...document.querySelectorAll('.modes button')].map((n) => n.textContent).join(',')`)) === 'Chat,Assistant,Code');
  check('what was chosen is in the settings file', /uses = \["chat", "ask", "code"\]/.test(readFileSync(join(home, 'config.toml'), 'utf8')));

  console.log('== chat: a message, a reply, the numbers ==');
  check('a new conversation is empty and shows the tree', await page(`!!document.querySelector('.empty .bits') && document.querySelectorAll('.empty .bits span').length > 100`));
  const figure = () => page(`Number(document.querySelector('.figure').firstChild.textContent.replace(',', ''))`);
  const empty = await figure();
  await say('Give me three tips for writing clear emails, as a list');
  check('the reply is there, as a list', (await page(`${lastReply}.querySelectorAll('li').length`)) >= 3);
  check('no raw markdown is left in it', await page(`!/\\*\\*/.test(${lastReply}.querySelector('.body').textContent)`));
  check('it carries its numbers', /read \d+ tokens.*first token/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)), await page(`${lastReply}.querySelector('.receipt').textContent`));
  check('the window meter took both messages in', (await figure()) > empty && (await page(`document.querySelectorAll('.wmeter .segm').length`)) === 3, `${empty} then ${await figure()} tokens`);
  check('the sidebar lists the conversation by its first message', /three tips/.test(await page(`document.querySelector('.side-list .side-item').textContent`)));
  check('the last reply has its figures in the details', /First token/.test(await page(`document.getElementById('inspector').textContent`)));
  await picture('2-chat');

  console.log('== chat: thinking, stopping, a trim ==');
  await page(`document.querySelectorAll('.toggle')[0].click()`);
  await say('What is 17 plus 26?');
  check('a reply that thought first has the answer, and its reasoning folded away', await page(`${lastReply}.querySelector('.body').textContent.includes('43') && !!${lastReply}.querySelector('details.reasoning') && !${lastReply}.querySelector('details.reasoning').open`));
  check('it is marked as having thought first', /thought first/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)));
  check('Think first holds for one message', await page(`document.querySelectorAll('.toggle')[0].getAttribute('aria-pressed') === 'false'`));
  await page(`document.querySelector('.composer textarea').focus()`);
  await send('Input.insertText', { text: 'Tell me a long story about a lighthouse keeper' });
  await press('Enter', 13);
  await waitFor(`${lastReply} && ${lastReply}.querySelector('.body').textContent.length > 80`, 'the story starts', 15000);
  check('the status says it is writing', (await status()) === 'Writing');
  await page(`document.querySelector('.send').click()`);
  await waitFor(sendIs('Send'), 'the reply stops', 8000);
  check('a stopped reply is kept and marked', /stopped/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)));
  // the window was started small (460 tokens, trimmed to 230): a few more turns and the oldest leave it
  for (const topic of ['a mutex', 'a semaphore', 'DNS', 'a hash table', 'a race condition', 'recursion']) {
    if (await page(`!!document.querySelector('.zone.outside')`)) break;
    await say(`In one sentence, what is ${topic}?`);
  }
  check('older messages have left the window and stand above the line', await page(`document.querySelectorAll('.zone.outside .msg').length > 0 && !!document.querySelector('.boundary')`), await page(`document.querySelector('.figure').textContent`));
  check('the notice says so', /left the model.s window/.test(await page(`document.querySelector('.notice').textContent`)));
  check('the window is under its high mark again', (await figure()) <= 460, await page(`document.querySelector('.figure').textContent`));
  await picture('3-chat-trimmed');

  console.log('== chat: a reload, a new conversation, search ==');
  const count = await page(`document.querySelectorAll('.msg').length`);
  await open();
  check('a reload shows the same conversation', (await page(`document.querySelectorAll('.msg').length`)) === count, `${count} messages`);
  check('and does not ask about the uses again', await page(`!document.querySelector('.boot')`));
  await page(`document.querySelector('.side-new').click()`);
  await waitFor(`!!document.querySelector('.empty')`, 'the new conversation is empty');
  await say('Write some code for a test');
  check('code comes in a card, with Copy and Save', await page(`!!${lastReply}.querySelector('.code pre') && ${lastReply}.querySelectorAll('.code-bar button').length === 2`));
  check('there are two conversations in the list now', (await page(`document.querySelectorAll('.side-list .side-item').length`)) === 2);
  await page(`(() => { const i = document.querySelector('.side-search input'); i.value = 'lighthouse'; i.dispatchEvent(new Event('input')); })()`);
  await waitFor(`!!document.querySelector('.side-list .snip mark')`, 'the search finds the story');
  check('the word that was looked for is marked', (await page(`document.querySelector('.side-list .snip mark').textContent.toLowerCase()`)).startsWith('lighthouse'));
  await page(`document.querySelector('.side-list .side-item').click()`);
  await waitFor(`/three tips/.test(document.querySelector('.toolbar h1').textContent)`, 'a hit opens its conversation');
  check('and the model goes on with that one', (await api('/api/state')).messages.length === count);

  console.log('== chat: one conversation is deleted ==');
  check('the sidebar holds its parts and no stray word', await page(`[...document.getElementById('sidebar').childNodes].every((n) => n.nodeType === 1)`), await page(`[...document.getElementById('sidebar').childNodes].filter((n) => n.nodeType !== 1).map((n) => n.textContent).join('|')`));
  await page(`(() => { const i = document.querySelector('.side-search input'); i.value = ''; i.dispatchEvent(new Event('input')); })()`);
  await waitFor(`${listed} === 2 && !document.querySelector('.side-list .snip')`, 'the list of conversations is back');
  // a name for the conversation that is open, and then its first message again
  await rightClick('three tips');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Rename')).click()`);
  await waitFor(`document.activeElement === document.querySelector('.side-rename')`, 'Rename puts a field in the conversation\'s place');
  await page(`(() => { const i = document.querySelector('.side-rename'); i.value = 'Email tips'; i.dispatchEvent(new Event('input')); })()`);
  await press('Enter', 13);
  await waitFor(`document.querySelector('.toolbar h1').textContent === 'Email tips' && /Email tips/.test(document.querySelector('.side-list').textContent) && !document.querySelector('.side-rename')`, 'the conversation goes by its new name, in the list and above the messages');
  const named = await api('/api/conversations');
  check('bonsai keeps the name, and the messages are as they were', named.list.some((c) => c.title === 'Email tips') && (await api('/api/state')).title === 'Email tips' && /three tips/.test((await api('/api/state')).messages[0].content), JSON.stringify(named.list.map((c) => c.title)));
  await rightClick('Email tips');
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Rename')).click()`);
  await waitFor(`document.activeElement === document.querySelector('.side-rename')`, 'the field is there again');
  await page(`(() => { const i = document.querySelector('.side-rename'); i.value = ''; i.dispatchEvent(new Event('input')); })()`);
  await press('Enter', 13);
  await waitFor(`/three tips/.test(document.querySelector('.toolbar h1').textContent) && /three tips/.test(document.querySelector('.side-list').textContent)`, 'an empty name gives the first message back');
  // the archive: out of the list, kept, found by a search, and back in the list once it is written in again
  await rightClick('Write some code');
  check('the right button opens a menu on the conversation', await page(`[...document.querySelectorAll('#window > .menu button')].map((b) => b.textContent).join('|') === 'Rename|Move to archive|Delete…'`), await page(`(document.querySelector('.menu') || {}).textContent`));
  await page(`[...document.querySelectorAll('.menu button')].find((b) => b.textContent.startsWith('Move to archive')).click()`);
  await waitFor(`${listed} === 1 && !document.querySelector('.foot-archive').hidden && /Archive\\s*1/.test(document.querySelector('.foot-archive').textContent)`, 'the conversation leaves the list, and the archive is offered');
  let lists = await api('/api/conversations');
  check('bonsai has it in the archive, whole, and a search still finds it', lists.list.length === 1 && lists.archive.list.length === 1 && lists.archive.list[0].messages === 2 && (await api('/api/search?q=code%20for%20a%20test')).hits[0].archived === true && (await api('/api/state')).messages.length === count, JSON.stringify(lists.archive));
  await page(`document.querySelector('.foot-archive').click()`);
  await waitFor(`/Write some code/.test(document.querySelector('.side-list').textContent) && document.querySelector('.side-list .side-label').textContent === 'Archive'`, 'the archive lists it');
  await page(`[...document.querySelectorAll('.side-list .side-item')].find((n) => /Write some code/.test(n.textContent)).click()`);
  await waitFor(`/Write some code/.test(document.querySelector('.toolbar h1').textContent) && /in the archive/.test(document.querySelector('.toolbar .meta').textContent)`, 'opened from the archive, it says where it is');
  await say('One more line about that test');
  lists = await api('/api/conversations');
  check('written in again, it is back in the list', lists.archive.list.length === 0 && lists.list.length === 2 && /Write some code/.test(lists.list[0].title) && !/in the archive/.test(await page(`document.querySelector('.toolbar .meta').textContent`)), JSON.stringify(lists.list.map((c) => c.title)));
  await waitFor(`/Nothing is in the archive/.test(document.querySelector('.side-list').textContent)`, 'the archive is empty again');
  await page(`document.querySelector('.side-item.back').click()`);
  await page(`[...document.querySelectorAll('.side-list .side-item')].find((n) => /three tips/.test(n.textContent)).click()`);
  await waitFor(`/three tips/.test(document.querySelector('.toolbar h1').textContent) && document.querySelectorAll('.msg').length === ${count} && document.querySelector('.foot-archive').hidden`, 'the first conversation is open again');

  await page(`document.querySelector('.composer textarea').focus()`);
  await send('Input.insertText', { text: 'half a thought' });
  await rightClick('Write some code');
  check('the menu is on that conversation', await page(`/Delete/.test((document.querySelector('#window > .menu') || {}).textContent || '') && /Write some code/.test(document.querySelector('.side-item.picked').textContent)`));
  await picture('3b-chat-menu');
  await page(`document.querySelector('.menu button.danger').click()`);
  check('Delete asks first, and names the conversation', /Write some code.*4 messages.*cannot be undone.*Move to archive/.test(await page(`document.querySelector('.dialog').textContent`)), await page(`document.querySelector('.dialog').textContent`));
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  await waitFor(`!document.querySelector('.dialog') && ${listed} === 1`, 'the conversation leaves the list');
  check('under the list there are three buttons, and no words', await page(`[...document.querySelectorAll('.side-foot button')].filter((b) => !b.hidden).length === 3 && ![...document.querySelectorAll('.side-foot button')].filter((b) => !b.hidden).some((b) => b.textContent.trim())`));
  const left = await api('/api/conversations');
  check('bonsai has deleted that one and kept the other', left.list.length === 1 && /three tips/.test(left.list[0].title) && (await api('/api/state')).messages.length === count, JSON.stringify(left.list.map((c) => c.title)));
  check('the one that is open stays as it was, with what was being typed', /three tips/.test(await page(`document.querySelector('.toolbar h1').textContent`)) && (await page(`document.querySelector('.composer textarea').value`)) === 'half a thought');
  const file = () => ['', '-wal'].map((end) => join(home, 'pocket.db' + end)).filter((f) => existsSync(f)).map((f) => readFileSync(f).toString('latin1')).join('');
  check('its text is gone from the file on disk, and the other\'s is there', !file().includes('Write some code for a test') && file().includes('lighthouse'));
  await page(`(() => { const i = document.querySelector('.composer textarea'); i.value = ''; i.dispatchEvent(new Event('input')); })()`);
  await page(`document.querySelector('.side-new').click()`);
  await waitFor(`!!document.querySelector('.empty')`, 'a new conversation is empty');
  await say('A passing remark about herons');
  await waitFor(`/herons/.test(document.querySelector('.side-list').textContent)`, 'the new conversation is listed');
  await rightClick('herons');
  await page(`document.querySelector('.menu button.danger').click()`);
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  await waitFor(`!document.querySelector('.dialog') && !!document.querySelector('.empty') && ${listed} === 1`, 'deleting the one that is open leaves a new, empty conversation');
  check('and bonsai is in that new one', (await api('/api/state')).messages.length === 0 && (await api('/api/search?q=herons')).messages === 0);
  await page(`document.querySelector('.side-list .side-item').click()`);
  await waitFor(`/three tips/.test(document.querySelector('.toolbar h1').textContent) && document.querySelectorAll('.msg').length === ${count}`, 'the conversation that was kept opens again');

  console.log('== chat: the adapter, unloading the model ==');
  const adapterSwitch = `document.querySelector('.adapter-row:not(.other-row) input')`;
  await page(`${adapterSwitch}.click()`);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Reloading the model'`, 'it says the model is being reloaded', 4000);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Ready' && ${adapterSwitch}.checked`, 'the adapter is on', 15000);
  await say('Hello with the adapter');
  check('a reply written with the adapter is marked so', /trained adapter/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)));
  await page(`${adapterSwitch}.click()`);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Ready' && !${adapterSwitch}.checked`, 'the adapter is off again', 15000);
  // the second model file: the same model with its refusals taken out
  await page(`document.querySelector('.other-row input').click()`);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Ready' && document.querySelector('.other-row input').checked`, 'the abliterated model is loaded', 15000);
  check('the window names the model that is loaded, and the adapter cannot be put on it', /Abliterated/.test(await page(`document.querySelector('.model-name').textContent`)) && await page(`document.querySelector('.adapter-row:not(.other-row) input').disabled`), await page(`document.querySelector('.model-name').textContent`));
  await say('Hello from the other model');
  check('a reply written by the abliterated model is marked so', /abliterated model/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)));
  await page(`document.querySelector('.other-row input').click()`);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Ready' && !document.querySelector('.other-row input').checked`, 'the default model is back', 15000);
  await say('And from the default one');
  check('and one by the default model is not', !/abliterated model/.test(await page(`${lastReply}.querySelector('.receipt').textContent`)) && !/Abliterated/.test(await page(`document.querySelector('.model-name').textContent`)));
  await page(`document.querySelector('.side-foot .model-btn').click()`);
  await page(`[...document.querySelectorAll('.popover button')].find((n) => n.textContent === 'Unload').click()`);
  await waitFor(`document.querySelector('.model-state .what').textContent === 'Unloaded'`, 'the model is unloaded', 8000);
  await say('Are you there?');
  check('the next message loads it again', (await status()) === 'Ready');

  console.log('== chat: what the model has read, kept on disk ==');
  // The stand-in forgets what it held when it is unloaded, as the real model does, and writes a slot to a file and takes it back.
  const notice = () => page(`document.querySelector('.notice').hidden ? '' : document.querySelector('.notice').textContent`);
  const unload = async () => {
    await page(`document.querySelector('.side-foot .model-btn').click()`);
    await page(`[...document.querySelectorAll('.popover button')].find((n) => n.textContent === 'Unload').click()`);
    await waitFor(`document.querySelector('.model-state .what').textContent === 'Unloaded'`, 'the model is unloaded', 8000);
  };
  const readOf = async () => { const m = (await api('/api/state')).messages; return m[m.length - 1].stats.read_tokens; };
  const readings = () => (existsSync(join(home, 'readings')) ? readdirSync(join(home, 'readings')).sort().join(',') : '');
  check('nothing is kept before the owner has said so', readings() === '' && /keep_reading = "ask"|^(?![\s\S]*keep_reading)/.test(readFileSync(join(home, 'config.toml'), 'utf8')), readings());
  await unload();
  await say('And what should the last line of such an email say?');
  const readAgain = await readOf();
  check('after a reply that waited for the reading, the chat asks whether to keep it', /read the conversation again/.test(await notice()) && (await page(`[...document.querySelectorAll('.notice button')].map((b) => b.textContent).join('|')`)) === 'Keep it|Read again each time', await notice());
  await picture('3b-chat-keep-asked');
  await page(`[...document.querySelectorAll('.notice button')].find((b) => b.textContent === 'Keep it').click()`);
  await waitFor(`/Kept from now on/.test(document.querySelector('.notice').textContent)`, 'the answer is taken', 4000);
  check('the answer is a setting in the file', /keep_reading = "on"/.test(readFileSync(join(home, 'config.toml'), 'utf8')));
  await say('And the subject line?');
  await unload();
  check('unloading writes the reading first, one file and its note', /^c\d+\.bin,c\d+\.json$/.test(readings()), readings());
  await say('And the greeting?');
  const readNew = await readOf();
  check('the next message takes it back and reads only what is new', readNew < readAgain / 2 && readNew < 60, `${readAgain} tokens read again before, ${readNew} now`);
  await waitFor(`DATA.config.reading.files === 1`, 'the page has heard that one is kept', 5000);
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="Settings"]').click()`);
  await page(`[...document.querySelectorAll('.sheet-nav button')].find((n) => n.textContent === 'Model').click()`);
  const keepRow = `[...document.querySelectorAll('.sheet .setting')].find((n) => n.querySelector('b').textContent === 'Keep what the model has read')`;
  check('Settings shows the switch on, and what is kept', await page(`${keepRow}.querySelector('input').checked && /1 conversation, \\d+ (kB|MB)/.test(${keepRow}.textContent)`), await page(`${keepRow}.textContent`));
  await picture('3c-settings-keep');
  await page(`${keepRow}.querySelector('input').click()`);
  await waitFor(`!${keepRow}.querySelector('input').checked`, 'the switch goes off', 4000);
  await sleep(300);
  check('switched off, every file is removed', readings() === '' && /keep_reading = "off"/.test(readFileSync(join(home, 'config.toml'), 'utf8')), readings());
  await page(`document.querySelector('.sheet .iconbtn[aria-label="Close"]').click()`);
  await unload();
  await say('And the sign-off?');
  check('and the chat does not ask again', !/read the conversation again/.test(await notice()), await notice());

  console.log('== the settings ==');
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="Settings"]').click()`);
  const tab = (name) => page(`[...document.querySelectorAll('.sheet-nav button')].find((n) => n.textContent === '${name}').click()`);
  const field = (label) => `[...document.querySelectorAll('.sheet .setting')].find((n) => n.querySelector('b').textContent === '${label}').querySelector('input')`;
  const type = async (label, value) => { await page(`${field(label)}.focus(); ${field(label)}.select()`); await send('Input.insertText', { text: value }); await press('Enter', 13); await sleep(350); };
  await tab('Window');
  await type('A reply', '700');
  check('a number that is typed is written to the settings file', /reply_max = 700/.test(readFileSync(join(home, 'config.toml'), 'utf8')) && (await api('/api/state')).context.reply_max === 700);
  await type('Trim it down to', '99999');
  check('one that cannot hold is refused, with the reason, and the field goes back', /takes a number from 200 to 360/.test(await page(`document.querySelector('.sheet-note').textContent`)) && (await page(`${field('Trim it down to')}.value`)) === '230' && /window_low = 230/.test(readFileSync(join(home, 'config.toml'), 'utf8')), await page(`document.querySelector('.sheet-note').textContent`));
  await tab('Appearance');
  await page(`[...document.querySelectorAll('.sheet .seg button')].find((n) => n.textContent === 'Dark').click()`);
  await sleep(300);
  check('the theme changes at once and is kept', (await page(`document.documentElement.dataset.theme`)) === 'dark' && /theme = "dark"/.test(readFileSync(join(home, 'config.toml'), 'utf8')));
  await picture('4-settings-dark');
  await page(`[...document.querySelectorAll('.sheet .seg button')].find((n) => n.textContent === 'Light').click()`);
  await tab('Uses');
  await page(`document.querySelectorAll('.sheet .setting input')[2].click()`);
  check('a use that is switched off leaves the sidebar', (await page(`document.querySelectorAll('.modes button').length`)) === 2);
  await page(`document.querySelectorAll('.sheet .setting input')[2].click()`);
  await press('Escape', 27);
  await open();
  check('after a reload the settings are as they were left', await page(`document.documentElement.dataset.theme === 'light' && DATA.config.budget.reply_max === 700 && document.querySelectorAll('.modes button').length === 3`));

  console.log('== the assistant: a question about a folder ==');
  await mode('Assistant');
  check('Ask is held back until there is something to ask about', await page(`document.querySelector('.runform .go .btn.primary').disabled`));
  await typePath(join(work, 'not-there'));
  await waitFor(`!!document.querySelector('.runform .turn-note.warn')`, 'a path that is not there is said to be');
  check('a wrong path is refused in words', /Not found/.test(await page(`document.querySelector('.runform .turn-note.warn').textContent`)));
  await typePath(project);
  await waitFor(`/3 files/.test(document.querySelector('.drop').textContent)`, 'the folder is taken');
  check('the folder is described as a run would read it', /calc\/.*3 files, \d+ characters/.test(await page(`document.querySelector('.drop').textContent`)), await page(`document.querySelector('.drop').textContent`));
  await ask('What does this project do?');
  await waitFor(`!!document.querySelector('.progress')`, 'the run starts', 6000);
  await waitFor(`document.querySelectorAll('.turn').length >= 1`, 'the first turn is on the page', 15000);
  await picture('5-assistant-running');
  // the model's state is said in the details of the chat, where the model is named
  const inChat = await page(`(() => { document.querySelectorAll('.modes button')[0].click(); const got = { held: document.querySelector('.composer textarea').disabled && /at work/.test(document.querySelector('.notice').textContent), what: document.querySelector('.model-state .what').textContent, sub: (document.querySelector('.model-state .sub') || {}).textContent }; document.querySelectorAll('.modes button')[1].click(); return got; })()`);
  check('the status says the model is at work in the box, not that it is unloaded', inChat.what === 'Working in the box', inChat.sub);
  check('chat waits while the run has the model', inChat.held);
  await waitFor(`!!document.querySelector('.answer')`, 'the run ends with an answer', 40000);
  check('the answer is shown', /handed over: \d+ characters/.test(await page(`document.querySelector('.answer .text').textContent`)), await page(`document.querySelector('.answer .text').textContent`));
  check('its three turns are listed, one with a sub-call', (await page(`document.querySelectorAll('.turn').length`)) === 3 && /1 sub-call/.test(await page(`document.querySelector('.answer .sum').textContent`)));
  check('the run is saved and listed as answered', /answered/.test(await page(`document.querySelector('.side-list .side-item').textContent`)) && /asks\/\d{8}-\d{6}\.json/.test(await page(`document.querySelector('.run .path').textContent`)));
  await picture('6-assistant-answered');

  console.log('== the assistant: a reload in the middle, stopping, no answer ==');
  await page(`document.querySelector('.side-new').click()`);      // what is attached to General stays attached
  await ask('Take it slow: what is in here?');
  await waitFor(`document.querySelectorAll('.turn').length >= 1`, 'the slow run is under way', 20000);
  await open();
  check('a reload opens on the run that is going on', await page(`!!document.querySelector('.progress') && /Take it slow/.test(document.querySelector('.run .question').textContent)`));
  await waitFor(`document.querySelectorAll('.turn').length >= 2`, 'and goes on with it', 30000);
  await page(`document.querySelector('.progress .btn').click()`);
  await waitFor(`!!document.querySelector('.answer.none')`, 'the run stops', 15000);
  check('a stopped run says so', /Stopped/.test(await page(`document.querySelector('.answer.none .text').textContent`)));
  await page(`document.querySelector('.side-new').click()`);
  await ask('Find no answer in this.');
  await waitFor(`!!document.querySelector('.answer.none')`, 'a run that repeats itself is ended', 40000);
  check('a run that kept writing the same thing is ended without an answer', /kept writing nearly the same thing/.test(await page(`document.querySelector('.answer.none .text').textContent`)));

  console.log('== the assistant: a project, and General reading it ==');
  check('a question is asked in General, and is kept with that', (await api('/api/runs')).asks[0].scope.id === 'general' && /^General/.test(await page(`document.querySelector('.places .place[aria-pressed="true"]').textContent`)));
  await page(`document.querySelector('.place.new').click()`);
  await waitFor(`document.activeElement === document.querySelector('.places .place-name')`, 'the name of a new project is asked for');
  await send('Input.insertText', { text: 'Calc' });
  await press('Enter', 13);
  await waitFor(`!!document.querySelector('.runform h2') && document.querySelector('.runform h2').textContent === 'Calc'`, 'a project is made and opened');
  check('a new project has nothing attached, is not read in General, and has no questions', await page(`!document.querySelector('.runform .drop:not(.empty-drop)') && !document.querySelector('.place-acts input').checked && document.querySelector('.runform .go .btn.primary').disabled && !document.querySelector('.side-list .side-item')`));
  await typePath(project);
  await waitFor(`/3 files/.test((document.querySelector('.runform .drop:not(.empty-drop)') || {}).textContent || '')`, 'the folder is attached to the project');
  await ask('What is in this project?');
  await waitFor(`!!document.querySelector('.answer')`, 'the question in the project is answered', 40000);
  const kept = (await api('/api/runs')).asks[0];
  check('the run is listed in its project, and kept with it', (await page(`document.querySelectorAll('.side-list .side-item').length`)) === 1 && kept.scope.name === 'Calc' && kept.source.kind === 'place' && kept.source.files === 3, JSON.stringify(kept.scope));
  check('the files are handed over under the name of what was attached', /<File>: calc\/README\.md/.test(await page(`document.querySelector('.turn').textContent`)), await page(`document.querySelector('.turn').textContent`));
  await page(`document.querySelector('.side-new').click()`);
  await page(`[...document.querySelectorAll('.runform .seg[aria-label="Model"] button')].find((n) => n.textContent === 'Abliterated').click()`);
  await ask('Once more, with the other model.');
  await waitFor(`!!document.querySelector('.answer')`, 'a question run with the second model file is answered', 40000);
  check('a run with the abliterated model is marked so, and kept so', /abliterated model/.test(await page(`document.querySelector('.run').textContent`)) && /Abliterated/.test((await api('/api/runs')).asks[0].model), (await api('/api/runs')).asks[0].model);
  await page(`document.querySelectorAll('.places .place')[0].click()`);
  check('General lists its own three questions, and the project with a switch', (await page(`document.querySelectorAll('.side-list .side-item').length`)) === 3 && (await page(`document.querySelectorAll('.read-row').length`)) === 1 && !(await page(`document.querySelector('.read-row input').checked`)));
  await page(`document.querySelector('.read-row input').click()`);
  await waitFor(`!!document.querySelector('.places .in-general')`, 'the project is switched on for General');
  check('what is kept says that General reads the project', (await api('/api/projects')).projects[0].inGeneral === true && existsSync(join(home, 'library.db')));
  await picture('6b-assistant-general');

  console.log('== code: a change, the diff, writing it ==');
  await mode('Code');
  await typePath(project);
  await waitFor(`/3 files/.test(document.querySelector('.drop').textContent)`, 'the project is taken');
  await ask('Add a notes file.');
  await waitFor(`!!document.querySelector('.review-card')`, 'the run ends with changes to review', 40000);
  check('the change is shown as a diff, with the tests run once more', (await page(`document.querySelectorAll('.diff-files button').length`)) === 1 && /NOTES\.md/.test(await page(`document.querySelector('.diff-file-head').textContent`)) && /every test passed/.test(await page(`document.querySelector('.review-top').textContent`)));
  check('nothing is written before you say so', !existsSync(join(project, 'NOTES.md')) && /not written yet/.test(await page(`document.querySelector('.review-top').textContent`)));
  await picture('7-code-review');
  await page(`document.querySelector('.review-foot .btn.primary').click()`);
  await waitFor(`/Written to/.test(document.querySelector('.review-foot').textContent)`, 'the change is written', 8000);
  check('then the file is in the folder', existsSync(join(project, 'NOTES.md')) && /stand-in/.test(readFileSync(join(project, 'NOTES.md'), 'utf8')));
  check('the list marks the run as written', /written/.test(await page(`document.querySelector('.side-list .side-item').textContent`)));
  // the same change once more, on the folder as it was; this time the folder changes before the change is written
  rmSync(join(project, 'NOTES.md'));
  await page(`document.querySelector('.side-new').click()`);
  await page(`document.querySelector('.recent button').click()`);
  await ask('Add a notes file again.');
  await waitFor(`!!document.querySelector('.review-card')`, 'a second run ends', 40000);
  writeFileSync(join(project, 'NOTES.md'), 'made by hand since\n');
  await page(`document.querySelector('.review-foot .btn.primary').click()`);
  await waitFor(`/Not written/.test(document.querySelector('.review-foot').textContent)`, 'the second change is refused', 8000);
  check('a change is refused when the folder changed since the run began, and the file is left alone', /a file of that name is there now/.test(await page(`document.querySelector('.review-foot').textContent`)) && readFileSync(join(project, 'NOTES.md'), 'utf8') === 'made by hand since\n', await page(`document.querySelector('.review-foot .where').textContent`));

  console.log('== the box ==');
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="The box"]').click()`);
  await page(`document.querySelector('.sheet-head .btn').click()`);
  await waitFor(`/6 of 6 held/.test(document.querySelector('.box-hero .big').textContent)`, 'the box\'s test runs to the end', 15000);
  check('each check is listed with what it found', (await page(`document.querySelectorAll('.sheet .check').length`)) === 6);
  await press('Escape', 27);

  console.log('== a narrow window ==');
  await send('Emulation.setDeviceMetricsOverride', { width: 820, height: 700, deviceScaleFactor: 1, mobile: false });
  await mode('Chat');
  await picture('8-narrow');
  if (await waitFor(`document.getElementById('inspector').dataset.open === 'false'`, 'the details step aside', 5000)) check('the details step aside', true);
  check('nothing overflows the page', await page(`document.documentElement.scrollWidth <= window.innerWidth`));
  await send('Emulation.setDeviceMetricsOverride', { width: 1340, height: 900, deviceScaleFactor: 1, mobile: false });

  console.log('== in the app\'s own window ==');
  // The window itself is app/bonsai.swift, which app/check.sh tries. Here a pretend one answers the page as that
  // program does, so that the page's half is checked: what it asks of the window, and when.
  const pretend = await send('Page.addScriptToEvaluateOnNewDocument', { source: `window.__asked = []; window.webkit = { messageHandlers: { bonsai: { postMessage: (m) => {
    window.__asked.push(m.do + (m.kind ? ':' + m.kind : ''));
    return Promise.resolve(m.do === 'ping' ? { window: '0.1.0', lightsEnd: 79 } : m.do === 'dropped' ? [${JSON.stringify(project)}] : m.do === 'choose' ? ${JSON.stringify(project)} : null);
  } } } };` });
  await open();
  const asked = () => page(`window.__asked.join(' ')`);
  const mouse = async (type, x, y, clickCount = 1) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount });
  check('the page knows it is in the app\'s own window, and offers the keys a browser keeps', await page(`Sim.OWN && document.documentElement.dataset.own === 'true' && document.querySelector('.side-new kbd').textContent === '⌘N'`));
  check('it keeps the room of the window\'s three lights free, as wide as the window says', await page(`(() => { const l = document.querySelector('#sidebar .titlebar .lights'), s = getComputedStyle(l); return s.visibility === 'hidden' && Math.round(l.getBoundingClientRect().width) === 59 && Math.round(document.querySelector('#sidebar .wordmark').getBoundingClientRect().left) === 93; })()`));
  await mouse('mousePressed', 640, 26); await mouse('mouseReleased', 640, 26);
  check('a press on the bar across the top asks the window to move', /drag/.test(await asked()), await asked());
  const drags = (await asked()).split('drag').length;
  await page(`document.querySelector('.toolbar .iconbtn[aria-label="Details"]').getBoundingClientRect().left`).then(async (x) => { await mouse('mousePressed', x + 14, 26); await mouse('mouseReleased', x + 14, 26); });
  check('a press on a button in the bar is the button\'s', (await asked()).split('drag').length === drags && (await page(`document.getElementById('inspector').dataset.open`)) === 'false');
  await page(`document.querySelector('.toolbar .iconbtn[aria-label="Details"]').click()`);
  await mouse('mousePressed', 640, 26, 2); await mouse('mouseReleased', 640, 26, 2);
  check('a double click on the bar asks the window to zoom', /zoom/.test(await asked()));
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'n', code: 'KeyN', windowsVirtualKeyCode: 78, nativeVirtualKeyCode: 78, modifiers: 4 });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'n', code: 'KeyN', windowsVirtualKeyCode: 78, nativeVirtualKeyCode: 78, modifiers: 4 });
  await waitFor(`!!document.querySelector('.empty')`, '⌘N opens a new conversation', 5000);
  check('⌘N opens a new conversation', await page(`!!document.querySelector('.empty')`));
  await mode('Assistant');
  await page(`document.querySelector('.side-new').click()`);
  await page(`[...document.querySelectorAll('.drop .pick button')].find((n) => n.textContent.includes('folder')).click()`);
  await waitFor(`!!document.querySelector('.drop .path') && /\\d files/.test(document.querySelector('.drop').textContent)`, 'the folder chosen in the window\'s sheet is taken', 8000);
  check('a folder is chosen in the window\'s own sheet, and bonsai says what it holds', /choose:folder/.test(await asked()) && /calc\//.test(await page(`document.querySelector('.drop').textContent`)));
  await page(`document.querySelector('.drop .btn').click()`);
  await page(`(() => { const e = new Event('drop', { bubbles: true, cancelable: true }); e.dataTransfer = { files: [{ name: 'calc', type: '', size: 0 }] }; document.getElementById('window').dispatchEvent(e); })()`);
  await waitFor(`!!document.querySelector('.drop .path') && /\\d files/.test(document.querySelector('.drop').textContent)`, 'what is dropped on the window is taken with its path', 8000);
  check('what is dropped on the window comes with its path', /dropped/.test(await asked()) && !(await page(`!!document.querySelector('.runform .turn-note.warn')`)));
  await send('Page.removeScriptToEvaluateOnNewDocument', { identifier: pretend.identifier });
  await open();
  check('in a browser\'s tab none of this is offered', await page(`!Sim.OWN && !document.querySelector('.side-new kbd') && getComputedStyle(document.querySelector('#sidebar .titlebar .lights')).display === 'none'`));

  console.log('== erase, and shut down ==');
  await page(`document.querySelector('.side-foot .iconbtn[aria-label="Settings"]').click()`);
  await page(`[...document.querySelectorAll('.sheet-nav button')].find((n) => n.textContent === 'History').click()`);
  await page(`document.querySelector('.sheet .btn.danger').click()`);
  await page(`document.querySelector('.dialog .btn.danger').click()`);
  await waitFor(`!document.querySelector('.dialog') && !!document.querySelector('.empty')`, 'the history is erased');
  const after = await api('/api/state');
  check('erase empties the store and leaves the saved runs', after.store.messages === 0 && (await api('/api/runs')).asks.length === 5, `${after.store.messages} messages stored`);
  check('the erased text is gone from the file on disk', !readFileSync(join(home, 'pocket.db')).includes('lighthouse'));
  await page(`document.querySelector('.side-foot .model-btn').click()`);
  await page(`[...document.querySelectorAll('.popover button')].find((n) => n.textContent.includes('Shut down')).click()`);
  await waitFor(`!!document.querySelector('.boot') && /bonsai has stopped/.test(document.querySelector('.boot h2').textContent)`, 'the page says bonsai has stopped');
  await picture('9-stopped');
  for (let i = 0; i < 80 && !exited; i++) await sleep(100);
  check('and bonsai itself has ended', exited);
} catch (e) {
  check('the run completed', false, e.message);
  try { await picture('failed'); } catch (e2) { /* the page is gone too */ }
} finally {
  check('no errors on the page', problems.length === 0, [...new Set(problems)].slice(0, 6).join(' | '));
  ws.close();
  chrome.kill();
  if (!exited) bonsai.kill('SIGINT');
  await sleep(500);
  rmSync(profile, { recursive: true, force: true });
  rmSync(work, { recursive: true, force: true });
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${failed.length ? 'FAILED: ' + failed.map((r) => r.name).join('; ') : 'ALL CHECKS PASSED'}  (pictures in ${shots})`);
process.exit(failed.length ? 1 : 0);
