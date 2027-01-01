#!/usr/bin/env node
// Drives the first browser page (the one file bonsai/page.html, served at /classic since the app's
// window took its place at /) in a real, headless Chrome and checks that it works: sending,
// thinking, stopping, trims shown in the transcript, new conversation, erase, shut down.
// Saves screenshots to look at. No packages needed: Node 22+ and Google Chrome.
// It talks to the real model. The app's window has its own check, with a stand-in for the model:
// node gui/live-check.mjs
//
// Usage: start bonsai on a throwaway data folder with a small window, then run this.
//   export BONSAI_HOME=$(mktemp -d)
//   printf '[budget]\nwindow_high = 500\nwindow_low = 250\nreply_max = 150\n' > "$BONSAI_HOME/config.toml"
//   bin/bonsai --no-open --port 8731 &
//   node measure/ui_check.mjs http://127.0.0.1:8731/classic /tmp/bonsai-ui-shots
//
// The last step presses "Shut down", so bonsai exits when this finishes.
//
// With --adapter it checks only the trained-adapter switch: a reply, switch on, a reply, switch off.
// That is two short replies and two reloads of the model, well under a minute.
//   node measure/ui_check.mjs --adapter http://127.0.0.1:8731/classic /tmp/bonsai-ui-shots

import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, existsSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const adapterOnly = process.argv.includes('--adapter');
const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const url = args[0] || 'http://127.0.0.1:8731/classic';
const shots = args[1] || join(tmpdir(), 'bonsai-ui-shots');
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
mkdirSync(shots, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const problems = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: !!ok, detail });
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`);
};

// ---- start Chrome with its own empty profile, so the real one is untouched
const profile = mkdtempSync(join(tmpdir(), 'bonsai-chrome-'));
const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--window-size=1280,860', 'about:blank',
], { stdio: 'ignore' });
let port;
for (let i = 0; i < 100 && !port; i++) {
  const f = join(profile, 'DevToolsActivePort');
  if (existsSync(f)) port = readFileSync(f, 'utf8').split('\n')[0].trim();
  else await sleep(100);
}
if (!port) { console.error('Chrome did not start'); process.exit(2); }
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
    return;
  }
  if (msg.method === 'Runtime.exceptionThrown') {
    problems.push('exception: ' + (msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text));
  } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
    problems.push('console.error: ' + msg.params.args.map((a) => a.value ?? a.description).join(' '));
  } else if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') {
    problems.push('log: ' + msg.params.entry.text);
  } else if (msg.method === 'Page.javascriptDialogOpening') {
    send('Page.handleJavaScriptDialog', { accept: true });   // the confirm() before erase and shut down
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const waitFor = async (expression, what, timeout = 90000) => {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    if (await evaluate(expression)) return true;
    await sleep(150);
  }
  check(`waited for: ${what}`, false, `not true after ${timeout / 1000} s`);
  return false;
};
const screenshot = async (name) => {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  const file = join(shots, name + '.png');
  writeFileSync(file, Buffer.from(data, 'base64'));
  return file;
};
const type = async (text) => {
  await evaluate(`document.getElementById('input').focus()`);
  await send('Input.insertText', { text });
};
const pressEnter = async () => {
  const key = { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, nativeVirtualKeyCode: 13 };
  await send('Input.dispatchKeyEvent', { type: 'keyDown', ...key });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', ...key });
};
const idle = `document.getElementById('send').textContent === 'Send' && !document.getElementById('input').disabled`;
const say = async (text) => {
  const before = await evaluate(`document.querySelectorAll('.msg.assistant .msg-stats').length`);
  await type(text);
  await pressEnter();
  await waitFor(`document.getElementById('send').textContent === 'Stop'`, 'reply started', 10000);
  await waitFor(idle, `reply finished: ${text.slice(0, 30)}`);
  return (await evaluate(`document.querySelectorAll('.msg.assistant .msg-stats').length`)) > before;
};
const lastReply = `[...document.querySelectorAll('.msg.assistant')].pop()`;
const tile = (section, label) =>
  `(() => { const t = [...document.querySelectorAll('#${section} .tile')].find((t) => t.querySelector('dt').textContent === '${label}'); return t ? t.querySelector('dd').textContent : null; })()`;

try {
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Log.enable');
  const scheme = (value) => send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value }] });
  await scheme('light');   // otherwise headless Chrome follows the system setting
  await send('Page.navigate', { url });

  console.log('== the page loads ==');
  await waitFor(`document.getElementById('status-label').textContent === 'Ready'`, 'status says Ready', 20000);
  check('the model name is shown', (await evaluate(`document.getElementById('model').textContent`)).endsWith('.gguf'));
  check('an empty conversation says so', await evaluate(`!!document.querySelector('#messages .empty')`));
  const startValue = await evaluate(`document.getElementById('ctx-value').textContent`);
  check('the context meter starts at the system prompt', /^\d+ tokens$/.test(startValue), startValue);
  await screenshot('1-empty');

  if (adapterOnly) {
    console.log('== the trained adapter switch ==');
    const stats = () => evaluate(`${lastReply}.querySelector('.msg-stats').textContent`);
    const text = () => evaluate(`${lastReply}.querySelector('.msg-body').textContent`);
    const header = () => evaluate(`document.getElementById('model').textContent`);
    const settled = (label) => `document.getElementById('adapter-label').textContent === '${label}' && `
      + `!document.getElementById('input').disabled && !document.getElementById('adapter').disabled`;
    check('the switch is offered and starts off',
      await evaluate(`!document.getElementById('adapter-section').hidden && !document.getElementById('adapter').checked`));
    check('a reply from the plain model', await say('Say hello in two words.'), JSON.stringify(await text()));
    check('it is not marked as trained', !(await stats()).includes('trained adapter'), await stats());

    let started = Date.now();
    await evaluate(`document.getElementById('adapter').click()`);
    await waitFor(`document.getElementById('status-label').textContent === 'Reloading the model'`, 'the page says it is reloading', 5000);
    check('typing is held back during the reload', await evaluate(`document.getElementById('input').disabled`));
    await waitFor(settled('On'), 'the adapter is on', 120000);
    check('switching on reloads the model', true, `${((Date.now() - started) / 1000).toFixed(1)} s`);
    check('the header names the adapter', (await header()).endsWith('+ trained adapter'), await header());
    await waitFor(`document.getElementById('status-label').textContent === 'Ready'`, 'status says Ready again', 20000);
    await screenshot('adapter-on');
    check('a reply from the trained model', await say('Say hello in two words.'), JSON.stringify(await text()));
    check('it is marked as trained', (await stats()).startsWith('trained adapter'), await stats());

    started = Date.now();
    await evaluate(`document.getElementById('adapter').click()`);
    await waitFor(settled('Off'), 'the adapter is off again', 120000);
    check('switching off reloads the model', !(await header()).includes('trained'), `${((Date.now() - started) / 1000).toFixed(1)} s`);
    const marks = await evaluate(`[...document.querySelectorAll('.msg.assistant .msg-stats')].map((n) => n.textContent.startsWith('trained adapter'))`);
    check('each reply keeps the mark of the setting it was written under', JSON.stringify(marks) === '[false,true]', JSON.stringify(marks));
    await screenshot('adapter-off');
  } else {
    console.log('== sending a message ==');
    check('a reply arrives and is logged', await say('Give me three tips for writing clear emails, as a short list.'));
    check('the list is rendered as a list', await evaluate(`${lastReply}.querySelectorAll('li').length >= 3`));
    check('no raw markdown markers are left', await evaluate(`!/\\*\\*|^\\s*[-*] /m.test(${lastReply}.querySelector('.msg-body').textContent)`));
    const stats = await evaluate(`${lastReply}.querySelector('.msg-stats').textContent`);
    check('the reply carries its numbers', /read \d+ tokens/.test(stats) && /first token/.test(stats), stats);
    check('the context meter moved', (await evaluate(`document.getElementById('ctx-value').textContent`)) !== startValue,
      await evaluate(`document.getElementById('ctx-value').textContent + ' ' + document.getElementById('ctx-of').textContent`));
    check('the meter bar has a width', await evaluate(`document.getElementById('ctx-fill').getBoundingClientRect().width > 4`));
    check('last-reply figures are shown', (await evaluate(tile('last-tiles', 'First token'))) !== null,
      'first token ' + await evaluate(tile('last-tiles', 'First token')));
    await waitFor(`!document.getElementById('machine-section').hidden`, 'machine readings appear', 8000);
    check('machine readings are shown', (await evaluate(tile('machine-tiles', 'Power'))) !== null,
      'power ' + await evaluate(tile('machine-tiles', 'Power')));
    check('stored-history count went up', (await evaluate(tile('store-tiles', 'Messages'))) === '2');

    console.log('== thinking ==');
    await evaluate(`document.getElementById('think').click()`);
    check('a thinking reply arrives', await say('What is 17 plus 26?'));
    check('the answer is right', await evaluate(`${lastReply}.querySelector('.msg-body').textContent.includes('43')`));
    check('the reasoning is kept, folded away', await evaluate(`(() => { const d = ${lastReply}.querySelector('details.reasoning'); return !!d && !d.open && d.querySelector('div').textContent.length > 20; })()`));
    check('the numbers line says it thought first', (await evaluate(`${lastReply}.querySelector('.msg-stats').textContent`)).startsWith('thought first'));
    await evaluate(`document.getElementById('think').click()`);
    await screenshot('2-after-thinking');

    console.log('== stopping a reply ==');
    await type('Write a very long story about a lighthouse keeper.');
    await pressEnter();
    await waitFor(`${lastReply}.querySelector('.msg-body').textContent.length > 60`, 'the story starts', 30000);
    check('the buttons lock while generating', await evaluate(`document.getElementById('new').disabled && document.getElementById('erase').disabled`));
    await evaluate(`document.getElementById('send').click()`);
    await waitFor(idle, 'the reply stops', 15000);
    check('the stopped reply is marked', (await evaluate(`${lastReply}.querySelector('.msg-stats').textContent`)).includes('stopped'));

    console.log('== filling the window ==');
    for (const topic of ['a mutex', 'a semaphore', 'DNS', 'a hash table', 'a race condition', 'recursion']) {
      await say(`In one sentence, what is ${topic}?`);
    }
    check('trimmed messages are marked off', await evaluate(`!!document.querySelector('.divider') && document.querySelectorAll('.msg.outside').length > 0`),
      await evaluate(`document.getElementById('ctx-messages').textContent`));
    check('the meter stays within its track', await evaluate(`(() => { const f = document.getElementById('ctx-fill').getBoundingClientRect(), m = document.getElementById('ctx-meter').getBoundingClientRect(); return f.right <= m.right + 0.5; })()`));
    check('nothing overflows sideways', await evaluate(`document.documentElement.scrollWidth <= window.innerWidth`));
    await screenshot('3-light');
    await evaluate(`document.querySelector('.divider').scrollIntoView({ block: 'center' })`);
    await screenshot('3b-light-divider');
    await scheme('dark');
    await sleep(200);
    check('dark mode has its own colours', await evaluate(`getComputedStyle(document.body).backgroundColor === 'rgb(13, 13, 13)'`));
    await screenshot('4-dark-divider');
    await scheme('light');
    await evaluate(`document.getElementById('transcript').scrollTop = 1e9`);
    await send('Emulation.setDeviceMetricsOverride', { width: 620, height: 900, deviceScaleFactor: 1, mobile: false });
    check('nothing overflows sideways when narrow', await evaluate(`document.documentElement.scrollWidth <= window.innerWidth`));
    await screenshot('5-narrow');
    await send('Emulation.clearDeviceMetricsOverride');

    console.log('== reloading the page ==');
    await send('Page.navigate', { url });
    await waitFor(`document.querySelectorAll('.msg').length >= 10`, 'the conversation is back after a reload', 15000);
    check('a reload shows the same conversation', true);

    console.log('== new conversation, then erase ==');
    const stored = await evaluate(tile('store-tiles', 'Messages'));
    await evaluate(`document.getElementById('new').click()`);
    await waitFor(`!!document.querySelector('#messages .empty')`, 'the transcript empties', 10000);
    check('a new conversation keeps the stored history', (await evaluate(tile('store-tiles', 'Messages'))) === stored, `${stored} messages stored`);
    await evaluate(`document.getElementById('erase').click()`);
    await waitFor(tile('store-tiles', 'Messages') + ` === '0'`, 'the store empties', 10000);
    check('erase empties the store', (await evaluate(tile('store-tiles', 'Messages'))) === '0');
    check('the chat still works after an erase', await say('Say hello in two words.'));

  }

  console.log('== shutting down ==');
  await evaluate(`document.getElementById('quit').click()`);
  await waitFor(`getComputedStyle(document.getElementById('stopped')).display === 'flex'`, 'the stopped screen shows', 10000);
  check('the page says bonsai has stopped', true);
  await screenshot('6-stopped');
} catch (e) {
  check('the run completed', false, e.message);
} finally {
  // the page reports its own failed requests after shut down; only earlier problems count
  check('no errors in the browser console', problems.length === 0, problems.slice(0, 5).join(' | '));
  ws.close();
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${failed.length ? 'FAILED: ' + failed.map((r) => r.name).join(', ') : 'ALL UI CHECKS PASSED'}  (screenshots in ${shots})`);
process.exit(failed.length ? 1 : 0);
