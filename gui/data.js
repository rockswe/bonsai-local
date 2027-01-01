// Sample data for the design prototype. Nothing here comes from a model at run time.
//
// The shapes follow the real program, so a screen designed on this data can be filled from it later:
//   a conversation's messages   as bonsai/store.py::conversation_messages plus reply_stats
//   the settings                as bonsai/config.py's defaults
//   a run of ask or code        as the events of bonsai/rlm.py::run (turn, reply, sub, output, limit)
//   a change                    as the patch bonsai/coding.py::diff_text writes
//   the box's checks            as bonsai/box/selftest.py reports them
// The first ask run is a real one of 2026-11-24 (six turns, 146 s), with the package's new name.

window.DATA = (() => {
  'use strict';
  const R = String.raw;
  const P = (...parts) => parts.join('\n\n');
  const fence = (lang, code) => '```' + lang + '\n' + code.replace(/^\n+|\n+$/g, '') + '\n```';
  const cutFence = (lang, code) => '```' + lang + '\n' + code.replace(/^\n+|\n+$/g, '');

  // ------------------------------------------------------------------ settings (config.py)

  const config = {
    version: '0.1.0',
    model: {
      name: 'Qwen3.5-9B', file: 'Qwen_Qwen3.5-9B-Q4_K_M.gguf', detail: '4-bit · 6.2 GB · llama.cpp',
      path: '~/.cache/pocket-rlm/models/qwen3.5-9b-q4_k_m/Qwen_Qwen3.5-9B-Q4_K_M.gguf',
      adapter: 'sft-loogle-a-epoch-3-lora-f16.gguf', adapterSize: '160 MB',
    },
    server: { context: 8192, sleep_idle_seconds: 900, drafting: 'draft-mtp' },
    budget: { window_high: 3000, window_low: 1500, reply_max: 600, think_max: 2500, long_max: 4000 },
    cooling: { max_temp: 75, max_fan_rpm: 3000, max_hold_seconds: 180, burst_seconds: 1.0, rest: 2.0 },
    ask: { max_turns: 12, max_minutes: 20, slot_tokens: 24576, sub_calls: 80 },
    code: { max_turns: 20, max_minutes: 30, test_command: '' },
    store: { messages: 1906, conversations: 37, path: '~/Library/Application Support/pocket-rlm/pocket.db' },
    // what the model has read of a conversation, kept on disk or not: 'ask' until the owner has said
    reading: { keep: 'ask', files: 0, bytes: 0, max_mb: 2048, path: '~/Library/Application Support/pocket-rlm/readings' },
    system_tokens: 61,
  };

  // ------------------------------------------------------------------ conversations

  const SCRIPT = R`
"""The most frequent error messages in a log file, with counts.

usage: python3 top_errors.py app.log [--top 10] [--since 2026-11-01]
"""

import argparse
import re
import sys
from collections import Counter

LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) (\w+) (.*)$")
HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
NUMBER = re.compile(r"\b\d+\b")


def read_lines(path):
    """Each line of the file, one at a time."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.rstrip("\n")


def parse(lines):
    """(date, time, level, message) for every line that has the usual shape."""
    for line in lines:
        m = LINE.match(line)
        if m:
            yield m.groups()


def since(records, first_day):
    """Only the records from first_day on. Dates in this form compare correctly as text."""
    for record in records:
        if first_day is None or record[0] >= first_day:
            yield record


def only_errors(records):
    for date, time, level, message in records:
        if level == "ERROR":
            yield f"{date} {time}", message


def normalise(message):
    """The message with what changes from line to line taken out, so repeats count as one."""
    message = HEX.sub("<hex>", message)
    message = NUMBER.sub("<n>", message)
    return message.strip()


def top_errors(path, how_many=10, first_day=None):
    counts = Counter()
    first_seen = {}
    records = since(parse(read_lines(path)), first_day)
    for stamp, message in only_errors(records):
        key = normalise(message)
        counts[key] += 1
        first_seen.setdefault(key, stamp)
    total = sum(counts.values())
    rows = [(key, n, first_seen[key]) for key, n in counts.most_common(how_many)]
    return rows, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logfile")
    ap.add_argument("--top", type=int, default=10, help="how many messages to list")
    ap.add_argument("--since", metavar="YYYY-MM-DD", help="leave out earlier days")
    args = ap.parse_args(argv)

    try:
        rows, total = top_errors(args.logfile, args.top, args.since)
    except OSError as e:
        print(f"cannot read {args.logfile}: {e}")
        return 1
    if not rows:
        print("no ERROR lines found")
        return 0

    width = len(str(rows[0][1]))
    for message, n, stamp in rows:
        share = 100 * n / total
        print(f"{n:>{width}}  {share:4.1f}%  {message}  (first at {stamp})")
    print(f"{total} ERROR lines in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
`;

  // The conversation the prototype opens on. The numbers add up the way the program would add them:
  // the long reply (message 8) took the window past 3,000 tokens ten messages later, the trim after
  // message 18 dropped whole exchanges from the front until 1,500 or fewer were left, and the two
  // messages since brought it to 1,724. So messages 1 to 8 are stored but outside the window.
  const generators = [
    ['user', '14:02', 30, 'What does a generator do that a list doesn\'t?'],
    ['assistant', '14:02', 62, P(
      'A list holds every item in memory at once. A generator makes each item when it is asked for the next one, so it can stand for a sequence too long to store.',
      'The cost: you can walk through a generator only once, and you cannot index into it.')],
    ['user', '14:05', 29, 'Show me one that reads a big log file line by line.'],
    ['assistant', '14:05', 105, P(
      'Open the file inside the function and `yield` each line:',
      fence('python', R`
def read_lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")
`),
      'Only one line is in memory at a time, whatever the size of the file. The file closes when the loop ends or the generator is dropped.')],
    ['user', '14:09', 27, 'Can I chain two of them, like a pipeline?'],
    ['assistant', '14:09', 172, P(
      'Yes. Each stage takes an iterable and yields from it:',
      fence('python', R`
def only_errors(lines):
    for line in lines:
        if " ERROR " in line:
            yield line

def timestamps(lines):
    for line in lines:
        yield line.split(" ", 1)[0]

for stamp in timestamps(only_errors(read_lines("app.log"))):
    print(stamp)
`),
      'Nothing runs until the `for` loop asks for the first item. Then one line at a time travels through all three stages.')],
    ['user', '14:14', 44, 'Write a complete script that reads app.log with these generators and prints the ten most frequent error messages, with counts.', { long: true }],
    ['assistant', '14:16', 1105, P(
      'Here is the whole script. It keeps the stages from before, adds one that filters by day, and counts messages after taking out the parts that change from line to line.',
      fence('python', SCRIPT),
      '- `normalise` turns `timeout after 31 s` and `timeout after 7 s` into the same key, so they are counted together.\n- `--since` compares dates as text, which is correct for dates written year first.\n- Nothing is held in memory but the counts, so the size of the log does not matter.'),
      { long: true, reply_ms: 118000, wall_ms: 123400, first_token_ms: 410, energy_j: 2460 }],
    ['user', '14:31', 38, 'Write a function that returns the n-th Fibonacci number without recursion.'],
    ['assistant', '14:31', 180, P(
      'Keep the last two numbers and step forward `n` times:',
      fence('python', R`
def fib(n):
    """The n-th Fibonacci number, counting from fib(0) = 0."""
    if n < 0:
        raise ValueError("n must not be negative")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
`),
      '`fib(10)` gives 55. It runs in time proportional to `n` and keeps two numbers, whatever the size of `n`. The recursive version does the same work again and again and gets slow near `fib(35)`.')],
    ['user', '14:33', 33, 'Now make it a generator that yields the sequence forever.'],
    ['assistant', '14:33', 240, P(
      'Drop the counter and `yield` inside an endless loop:',
      fence('python', R`
def fibs():
    """Every Fibonacci number, one at a time, without end."""
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b
`),
      'It never ends on its own, so the caller decides when to stop:',
      fence('python', R`
for x in fibs():
    if x > 1000:
        break
    print(x)
`),
      'Each call to `fibs()` starts a fresh sequence. Two loops over two calls do not disturb each other, but two loops over the same generator object share one position.')],
    ['user', '14:36', 31, 'How would I take just the first ten from it?'],
    ['assistant', '14:36', 170, P(
      'Use `islice` from the standard library:',
      fence('python', R`
from itertools import islice

first_ten = list(islice(fibs(), 10))
# [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
`),
      '`islice` stops asking after ten items, so the endless loop inside `fibs` is never a problem. To skip ahead, give it a start as well: `islice(fibs(), 10, 20)` is the next ten.')],
    ['user', '14:41', 36, 'Explain how the line `a, b = b, a + b` works, step by step.'],
    ['assistant', '14:41', 340, P(
      'Python works out the whole right side first, and only then assigns.',
      '1. It reads the current `a` and `b`. Say they are 3 and 5.\n2. It builds the pair `(b, a + b)`, which is `(5, 8)`. Nothing has been assigned yet.\n3. It unpacks the pair: `a` becomes 5 and `b` becomes 8.',
      'Written without the pair you would need a helper variable:',
      fence('python', R`
old_a = a
a = b
b = old_a + b
`),
      '**The order matters.** If you wrote `a = b` and then `b = a + b` on two lines, the second line would already see the new `a`, and you would get `b = 5 + 5`.',
      'The same trick swaps two variables in one line: `x, y = y, x`.')],
    ['user', '14:44', 27, 'Could fib overflow for a big n?'],
    ['assistant', '14:44', 290, P(
      'Not in Python. Its integers grow as large as memory allows, so `fib(1000)` is exact: a number with 209 digits.',
      'What does change is the cost:',
      '- Each addition takes longer as the numbers get longer, so the loop is no longer strictly proportional to `n`.\n- `fib(1_000_000)` has about 209,000 digits and takes several seconds.\n- Printing such a number is slower than computing it. Python refuses to turn an integer of more than 4,300 digits into text unless you raise the limit with `sys.set_int_max_str_digits`.',
      'In languages with integers of a fixed size the answer is different: a signed 64-bit integer overflows at `fib(93)`.'),
      { trimmed: true }],
    ['user', '14:52', 28, 'Add a test for fib with unittest.'],
    ['assistant', '14:52', 250, P(
      'Put this in `test_fib.py` next to the function:',
      fence('python', R`
import unittest

from fib import fib


class FibTest(unittest.TestCase):
    def test_first_values(self):
        self.assertEqual([fib(n) for n in range(8)], [0, 1, 1, 2, 3, 5, 8, 13])

    def test_a_large_value_is_exact(self):
        self.assertEqual(fib(90), 2880067194370816120)

    def test_negative_is_refused(self):
        with self.assertRaises(ValueError):
            fib(-1)


if __name__ == "__main__":
    unittest.main()
`),
      'Run it with `python3 -m unittest test_fib`. The second test would fail in a language where numbers that large lose precision.')],
  ];

  const tetris = cutFence('html', R`
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Tetris</title>
<style>
  body { margin: 0; background: #111; color: #eee; font: 16px system-ui; display: flex; justify-content: center; }
  canvas { background: #000; margin-top: 24px; border: 2px solid #444; }
  #side { margin: 24px 0 0 18px; line-height: 1.6; }
</style>
</head>
<body>
<canvas id="board" width="300" height="600"></canvas>
<div id="side">Score: <span id="score">0</span><br>Arrows move, Up turns, Space drops</div>
<script>
const COLS = 10, ROWS = 20, SIZE = 30;
const SHAPES = {
  I: [[1, 1, 1, 1]],
  O: [[1, 1], [1, 1]],
  T: [[0, 1, 0], [1, 1, 1]],
  S: [[0, 1, 1], [1, 1, 0]],
  Z: [[1, 1, 0], [0, 1, 1]],
  J: [[1, 0, 0], [1, 1, 1]],
  L: [[0, 0, 1], [1, 1, 1]],
};
const COLORS = { I: "#3cc", O: "#cc3", T: "#a3c", S: "#3c3", Z: "#c33", J: "#36c", L: "#c83" };
const ctx = document.getElementById("board").getContext("2d");
let grid = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
let piece = null, score = 0, dropEvery = 600, last = 0;

function collides(p, dx, dy) {
  return p.cells.some((row, r) => row.some((on, c) => {
    if (!on) return false;
    const x = p.x + c + dx, y = p.y + r + dy;
    return x < 0 || x >= COLS || y >= ROWS || (y >= 0 && grid[y][x]);
  }));
}

function spawn() {
  const kind = "IOTSZJL"[Math.floor(Math.random() * 7)];
  piece = { kind, cells: SHAPES[kind].map((row) => row.slice()), x: 3, y: 0 };
  if (collides(piece, 0, 0)) {
`);

  const conversations = [
    { id: 37, day: 'Today', rows: generators },
    { id: 36, day: 'Today', rows: [
      ['user', '11:20', 41, 'Draft a short note declining Thursday\'s planning meeting. I have an appointment I can\'t move.'],
      ['assistant', '11:20', 118, P('Subject: Thursday\'s planning meeting', 'Hi Maya,', 'I won\'t be able to join the planning meeting on Thursday: I have an appointment at that time that I can\'t move. I\'ll read the notes afterwards and send my comments by Friday morning.', 'If anything needs my input before then, a message is the quickest way to reach me.', 'Thanks,\n[your name]')],
      ['user', '11:22', 24, 'Shorter, and less formal.'],
      ['assistant', '11:22', 52, 'Hi Maya, I can\'t make Thursday\'s planning meeting: I have an appointment I can\'t move. I\'ll read the notes and send comments by Friday morning. Thanks!'],
    ] },
    { id: 35, day: 'Today', rows: [
      ['user', '09:14', 25, 'What is 17 plus 26?', { think: true }],
      ['assistant', '09:14', 22, '17 plus 26 is **43**.', { think: true, reply_tokens: 268, reply_ms: 9900, wall_ms: 10300 }],
      ['user', '09:16', 37, 'A farmer has 17 sheep. All but 9 run away. How many are left?', { think: true }],
      ['assistant', '09:17', 31, '9 sheep are left. "All but 9" means that 9 did not run away.', {
        think: true, reply_tokens: 1184, reply_ms: 43900, wall_ms: 44400,
        reasoning: 'The question is a classic trick. The farmer has 17 sheep. "All but 9 run away" does not mean that 9 run away. It means that every sheep except 9 runs away.\n\nSo the number that ran away is 17 - 9 = 8, and the number left is 9.\n\nCheck the reading: "all but X" means "all except X". All except 9 ran away, so 9 remain. Yes.\n\nA common wrong answer is 8, from reading it as 17 - 9. That is the number that left, not the number that stayed.\n\nThe system prompt says to answer directly and not to repeat the timestamp. One short sentence, then one more to say why, since the wording is what trips people up.' }],
    ] },
    { id: 34, day: 'Yesterday', when: 'Wed', rows: [
      ['user', '21:40', 39, 'Write Tetris as one HTML file. Keyboard controls, a score, and nothing loaded from outside.'],
      ['assistant', '21:40', 612, 'One file, drawn on a canvas, with the seven pieces and a score:\n\n' + tetris, { stop: 'limit', cut_off: true, reply_tokens: 600 }],
    ] },
    { id: 33, day: 'Yesterday', when: 'Wed', rows: [
      ['user', '16:08', 34, 'Why does my Docker build re-run pip install every time I change a source file?'],
      ['assistant', '16:08', 214, P(
        'Because the layer that runs `pip install` comes after a `COPY` that includes your source. Docker reuses a layer only if everything before it is unchanged, so any edited file throws away the install as well.',
        'Copy the requirements first, install, and copy the rest afterwards:',
        fence('dockerfile', R`
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
`),
        'Now the install layer is rebuilt only when `requirements.txt` changes.')],
    ] },
    { id: 32, day: 'Yesterday', when: 'Wed', rows: [
      ['user', '10:51', 28, 'Give me three tips for writing clear emails, as a short list.'],
      ['assistant', '10:51', 96, '- **Say what you need in the first line.** The reader should not have to reach the end to find the question.\n- **One subject per email.** Two requests in one message usually get one answer.\n- **End with the next step and who takes it,** with a date if there is one.'],
    ] },
    { id: 31, day: 'Earlier', when: 'Sat', rows: [
      ['user', '18:20', 22, 'In one sentence, what is a mutex?'],
      ['assistant', '18:20', 44, 'A mutex is a lock that lets only one thread at a time run a piece of code or touch a piece of data, so that two threads cannot change it at once.'],
    ] },
    { id: 30, day: 'Earlier', when: 'Sat', rows: [
      ['user', '12:03', 31, 'A name for a small command-line tool that renames photos by the date they were taken?'],
      ['assistant', '12:03', 88, 'A few that say what it does:\n\n- `datename`\n- `shotdate`\n- `photostamp`\n- `bydate`\n\n`datename` is the plainest and the easiest to type.'],
    ] },
    { id: 29, day: 'Earlier', when: '20 Nov', rows: [
      ['user', '08:47', 30, 'Put this cron line into plain words: 0 7 * * 1-5'],
      ['assistant', '08:47', 39, 'At 7:00 in the morning on every weekday, Monday to Friday.'],
    ] },
  ];

  // Turn the short rows into messages with the numbers a reply is logged with.
  let nextId = 4100;
  for (const c of conversations) {
    const iso = c.day === 'Today' ? '2026-11-26' : c.day === 'Yesterday' ? '2026-11-25' : '2026-11-21';
    c.messages = c.rows.map(([role, at, tokens, content, extra = {}]) => {
      const m = { id: nextId++, role, content, created_at: `${iso}T${at}:00`, tokens, cut_off: !!extra.cut_off, in_window: true };
      if (role === 'user') { m.asked = { think: !!extra.think, long: !!extra.long }; return m; }
      const reply = extra.reply_tokens || tokens - 12;
      const speed = 26 + ((m.id * 7) % 3);
      const first = extra.first_token_ms || 300 + ((m.id * 13) % 90);
      const replyMs = extra.reply_ms || Math.round(reply / speed * 1000);
      const wall = extra.wall_ms || first + replyMs + 60;
      m.stats = {
        think: extra.think ? 1 : 0, long: !!extra.long, adapter: null, read_tokens: 38 + ((m.id * 5) % 8),
        first_token_ms: first, reply_tokens: reply, reply_ms: replyMs, wall_ms: wall,
        energy_j: extra.energy_j || Math.round(wall / 1000 * 39.5), stop: extra.stop || 'eos', trimmed: extra.trimmed ? 1 : 0,
      };
      if (extra.reasoning) m.reasoning = extra.reasoning;
      return m;
    });
    delete c.rows;
    c.title = c.messages[0].content;
    c.when = c.when || c.messages[c.messages.length - 1].created_at.slice(11, 16);
  }
  // the trim described above: the first eight messages of the open conversation are outside the window
  conversations[0].messages.slice(0, 8).forEach((m) => { m.in_window = false; });
  conversations[0].messages[19].stats.prompt_tokens = 1474;

  // What the pretend model says when you type something. The texts say what they are.
  const replies = {
    plain: [
      P('This is a sample reply. The prototype has no model behind it, so the text is the same whatever you ask, and it arrives at about the speed the 9B writes on an M3 Pro: 27 tokens a second.',
        'What is real is everything around it. The window meter on the right has taken in your message and is taking in this reply, and the line under the reply will give the numbers the program logs for a turn.'),
      P('A second sample, with code in it. This is the rule that decides what leaves the window, as `bonsai/prompt.py` has it:',
        fence('python', R`
def choose_window_start(messages, high, low):
    total = sum(tokens for _, _, tokens in messages)
    if total <= high:
        return None                      # no trim needed
    starts = [i for i, (_, role, _) in enumerate(messages) if role == "user"]
    for start in starts[1:]:
        if sum(t for _, _, t in messages[start:]) <= low:
            return messages[start][0]    # the first message that stays
    return messages[starts[-1]][0]
`),
        'Whole exchanges go from the front, a question together with its reply, and the newest exchange always stays. Send a few more messages and you will see it happen in the meter.'),
      '- **Dropped turns are not deleted.** They leave the window, not the store, and stay in the transcript above the line.\n- **A normal turn reads about 40 new tokens,** because the prompt only ever grows at its end.\n- **The first token comes in about a third of a second.**',
    ],
    think: {
      reasoning: 'The user sent a message in the design prototype with "Think first" switched on. There is no model here, so this reasoning is a sample too.\n\nWhat would really happen: the model reasons before it answers, and that costs tokens. "What is 17 plus 26" took 230 to 320 tokens of reasoning, and a simple riddle 1,100 to 1,800 tokens and 34 to 55 seconds.\n\nThe reasoning is shown while it is written and folded away once the answer starts. Only the answer is stored.',
      answer: 'Thinking is on for this one message only. The reasoning above is shown while it is written and then folded away, and only this answer is kept in the store.',
    },
    long: P('A long reply may run to 4,000 tokens, enough for a whole small program. It is written in bursts of one second with two seconds of rest for each, so the Mac stays cool: about three times slower than flat out.',
      fence('python', SCRIPT.split('\n').slice(0, 44).join('\n')),
      'The sample stops here. A real one goes on to the end of the program.'),
  };

  // ------------------------------------------------------------------ ask: questions about a file or a folder

  const asks = [
    {
      id: 'ask-1', day: 'Today', when: '13:20', saved: '~/Library/Application Support/pocket-rlm/asks/20261126-132004.json',
      source: { kind: 'folder', name: 'bonsai', path: '~/Desktop/bonsai/bonsai', files: 26, chars: 278676, leftOut: 1 },
      question: 'What is the largest request body, in bytes, that the browser page\'s local web server accepts?',
      adapter: true, pace: 'cool', maxTurns: 12, maxMinutes: 20,
      turns: [
        { says: 'I\'ll start by inspecting the context to understand its structure.',
          code: 'print(len(context))\nprint(context[:1500])',
          out: R`278676
<File>: __init__.py
"""bonsai: a local assistant that keeps history outside the model's window."""

__version__ = "0.1.0"

<File>: __main__.py
"""Command line entry: ` + '`python3 -m bonsai`' + R`."""

from __future__ import annotations

import argparse
import sys`, more: 21, tokens: 34, seconds: 6, read: 682, reused: 0, watts: 21, cpu: 55 },
        { says: 'This is a Python package. The question is about the browser page\'s local web server request body limit. Let me find the relevant server configuration.',
          code: R`import re
# Find files mentioning server, config, or body
for m in re.finditer(r"<File>: ?([^.]+)\.py", context):
    print(m.group(1))`,
          out: '__init__\n__main__\nask\nchain\nclient\ncoding\nconfig\nenergy\nprompt\nrlm\nserver\nsession\nstore\nterminal', more: 10, tokens: 79, seconds: 12, read: 499, reused: 678, watts: 22, cpu: 58 },
        { says: 'The `server` and `config` modules are likely relevant. Let me search for body size limits.',
          code: R`import re
# Search for body-related config
for m in re.finditer(r"<File>: ?([^.]+)\.py", context):
    name = m.group(1)
    start = m.end()
    chunk = context[start:start+3000]
    if re.search(r"body|limit|max|size|accept", chunk, re.IGNORECASE):
        print("=== ", name, " ===")
        print(chunk[:800])
        print("...")`,
          out: R`===  __init__  ===

"""bonsai: a local assistant that keeps history outside the model's window."""

__version__ = "0.1.0"

<File>: __main__.py
"""Command line entry: ` + '`python3 -m bonsai`' + R`."""

from __future__ import annotations

import argparse
import sys
`, more: 402, tokens: 136, seconds: 16, read: 195, reused: 1173, watts: 23, cpu: 60 },
        { says: 'The `web` module is the browser front end. Let me look at it directly for body size limits.',
          code: R`import re
# Find the web module boundaries
m = re.search(r"<File>: ?web\.py", context)
print("web.py start:", m.start() if m else None)
print("web.py end:", re.search(r"<File>: ?([^.]+)\.py", context[m.end():]).start() + m.end() if m else None)`,
          out: 'web.py start: 170284\nweb.py end: 187348', more: 0, tokens: 107, seconds: 43, read: 3732, reused: 1364, watts: 23, cpu: 63 },
        { says: 'Let me extract the full web.py content.',
          code: R`web_start = re.search(r"<File>: ?web\.py", context).end()
web_end = re.search(r"<File>: ?([^.]+)\.py", context[web_start:]).start() + web_start
print("web.py length:", web_end - web_start)
print(context[web_start:web_end])`,
          out: R`web.py length: 17050

"""The browser front end: a small web server on this machine only, around one Session.

Safety, since this server can read and erase private chat history:
  - it listens on 127.0.0.1 only;
  - every request must name this server in its Host header, which blocks DNS-rebinding tricks;
  - every API call must carry a secret token that only the served page knows, sent in a custom
    header, so another web site open in the same browser cannot drive it.
"""

from __future__ import annotations

import hmac`, more: 362, tokens: 87, seconds: 11, read: 185, reused: 5092, watts: 22, cpu: 62 },
        { says: P('Found it. The `MAX_BODY` constant is defined at the top of `web.py`:', fence('python', 'MAX_BODY = 2 * 1024 * 1024'),
            'This equals 2,097,152 bytes (2 MiB). The `_body()` method checks `if length < 0 or length > MAX_BODY: return None`, so the largest request body accepted is exactly `MAX_BODY` bytes.', 'Let me verify the calculation and submit.'),
          code: 'answer["content"] = str(2 * 1024 * 1024)\nanswer["ready"] = True\nprint(answer["content"])',
          out: '2097152', more: 0, tokens: 147, seconds: 58, read: 4165, reused: 5273, watts: 22, cpu: 64 },
      ],
      result: { answer: '2097152', stop: 'answered', at_limit: false, turns: 6, blocks: 6, sub_calls: 0, seconds: 146, rested: 106, hottest: 64,
                tokens: { written: 590, read: 9458, reused: 13580 } },
    },
    {
      id: 'ask-2', day: 'Today', when: '10:02', saved: '~/Library/Application Support/pocket-rlm/asks/20261126-100231.json',
      source: { kind: 'file', name: 'match.log', path: '~/Downloads/match.log', files: 1, chars: 2281906, leftOut: 0 },
      question: 'Which player won the most rounds?',
      adapter: false, pace: 'cool', maxTurns: 12, maxMinutes: 20,
      turns: [
        { says: 'I\'ll look at the size and the first lines before anything else.', code: 'print(len(context))\nprint(context[:160])',
          out: '2281906\n[round 1] north plays 7H, east plays KH, south plays 2H, west plays 9H\n[round 1] won by east', more: 0, tokens: 52, seconds: 19, read: 640, reused: 0, watts: 22, cpu: 58 },
        { says: 'Every round ends with a "won by" line. Counting those is enough.',
          code: R`import re
from collections import Counter
wins = Counter(re.findall(r"won by (\w+)", context))
print(wins.most_common())`,
          out: '[(\'east\', 9412), (\'north\', 9106), (\'west\', 8877), (\'south\', 8790)]', more: 0, tokens: 71, seconds: 26, read: 96, reused: 690, watts: 23, cpu: 61 },
        { says: '', code: 'answer["content"] = "east, with 9,412 rounds"\nanswer["ready"] = True', out: '', more: 0, tokens: 34, seconds: 13, read: 58, reused: 857, watts: 22, cpu: 60 },
      ],
      result: { answer: 'east, with 9,412 rounds', stop: 'answered', at_limit: false, turns: 3, blocks: 3, sub_calls: 0, seconds: 61, rested: 40, hottest: 61,
                tokens: { written: 157, read: 794, reused: 1547 } },
    },
    {
      id: 'ask-3', day: 'Yesterday', when: 'Wed', saved: '~/Library/Application Support/pocket-rlm/asks/20261125-171155.json',
      source: { kind: 'file', name: 'acme-10k-2025.txt', path: '~/Documents/filings/acme-10k-2025.txt', files: 1, chars: 2412077, leftOut: 0 },
      question: 'By how much did operating income change from fiscal 2023 to fiscal 2025?',
      adapter: true, pace: 'cool', maxTurns: 12, maxMinutes: 20,
      turns: [
        { says: 'I\'ll turn the question into parameters first.',
          code: R`spec = llm_query(
    "Compile TASK into one JSON object with keys metric, years, unit_hint. "
    "TASK: By how much did operating income change from fiscal 2023 to fiscal 2025?"
)
print(spec)`,
          subs: { count: 1, in: 96, out: 41, seconds: 3 },
          out: '{"metric": "operating income", "years": [2023, 2025], "unit_hint": "millions of dollars"}', more: 0, tokens: 88, seconds: 14, read: 701, reused: 0, watts: 22, cpu: 57 },
        { says: 'The filing is long. I\'ll find the passages that state operating income and have each one read on its own.',
          code: R`import json, re
task = json.loads(spec)
hits = [m.start() for m in re.finditer(r"(?i)operating income", context)]
print(len(hits), "mentions")

# one window of text around each cluster of mentions
windows, last = [], -10**9
for at in hits:
    if at - last > 6000:
        windows.append(context[max(0, at - 1500): at + 4500])
    last = at
print(len(windows), "passages")

prompts = [
    "From this passage of an annual report, give operating income for fiscal "
    f"{task['years'][0]} and {task['years'][1]} in {task['unit_hint']} as JSON "
    '{"2023": number or null, "2025": number or null}. Passage:\n' + w
    for w in windows[:6]
]
for found in llm_query_batched(prompts):
    print(found)`,
          subs: { count: 6, in: 9870, out: 126, seconds: 44 },
          out: '147 mentions\n19 passages\n{"2023": null, "2025": null}\n{"2023": 412.6, "2025": 497.1}\n{"2023": 412.6, "2025": 497.1}\n{"2023": null, "2025": 497.1}\n{"2023": 412.6, "2025": null}\n{"2023": null, "2025": null}', more: 0, tokens: 318, seconds: 172, read: 240, reused: 789, watts: 23, cpu: 66 },
        { says: 'Three passages give both figures and they agree. The change:', code: 'a, b = 412.6, 497.1\nprint(round(b - a, 1), round(100 * (b - a) / a, 1))',
          out: '84.5 20.5', more: 0, tokens: 64, seconds: 24, read: 152, reused: 1347, watts: 22, cpu: 65 },
        { says: '', code: 'answer["content"] = "Operating income rose by $84.5 million, from $412.6 million in fiscal 2023 to $497.1 million in fiscal 2025 (20.5%)."\nanswer["ready"] = True',
          out: '', more: 0, tokens: 71, seconds: 27, read: 44, reused: 1563, watts: 22, cpu: 64 },
      ],
      result: { answer: 'Operating income rose by $84.5 million, from $412.6 million in fiscal 2023 to $497.1 million in fiscal 2025 (20.5%).', stop: 'answered', at_limit: false,
                turns: 4, blocks: 4, sub_calls: 7, seconds: 290, rested: 193, hottest: 66, tokens: { written: 708, read: 11103, reused: 3699 } },
    },
    {
      id: 'ask-4', day: 'Yesterday', when: 'Wed', saved: '~/Library/Application Support/pocket-rlm/asks/20261125-143308.json',
      source: { kind: 'folder', name: 'bonsai', path: '~/Desktop/bonsai/bonsai', files: 26, chars: 278676, leftOut: 1 },
      question: 'Which signal does the heat-control code send to freeze the model server during its rests?',
      adapter: false, pace: 'cool', maxTurns: 4, maxMinutes: 20,
      turns: [
        { says: 'First the size of the context and how it begins.', code: 'print(len(context))\nprint(context[:300])',
          out: '278676\n<File>: __init__.py\n"""bonsai: a local assistant that keeps history outside the model\'s window."""\n\n__version__ = "0.1.0"', more: 2, tokens: 41, seconds: 15, read: 655, reused: 0, watts: 22, cpu: 57 },
        { says: 'A folder of Python files. I\'ll look for every place a signal is named.',
          code: R`import re
for m in re.finditer(r"signal\.\w+", context):
    line_start = context.rfind("\n", 0, m.start()) + 1
    print(context[line_start: context.find("\n", m.end())].strip())`,
          out: 'os.kill(pid, signal.SIGCONT)\nos.kill(pid, signal.SIGTERM)\nself._kill(self.pid, signal.SIGSTOP)\nself._kill(self.pid, signal.SIGCONT)\nproc.send_signal(signal.SIGINT)', more: 0, tokens: 96, seconds: 34, read: 88, reused: 694, watts: 23, cpu: 60 },
        { says: 'Several signals. I need to see which file and function each one is in.',
          code: R`for m in re.finditer(r"signal\.SIG(STOP|CONT)", context):
    file_at = context.rfind("<File>: ", 0, m.start())
    def_at = context.rfind("def ", 0, m.start())
    print(context[file_at: context.find("\n", file_at)], "|", context[def_at: context.find("\n", def_at)])`,
          out: '<File>: server.py | def _wake(pid: int) -> None:\n<File>: throttle.py | def _pause(self) -> bool:\n<File>: throttle.py | def _resume(self) -> None:', more: 0, tokens: 118, seconds: 41, read: 131, reused: 876, watts: 23, cpu: 62 },
        { says: 'The pause is in `throttle.py`. I\'ll read `_pause` to be sure it is the one used for the rests.',
          code: R`at = context.find("def _pause(self)")
print(context[at: at + 700])`,
          out: R`def _pause(self) -> bool:
        with self._lock:
            if not self.pid or self._gone or self._closed or not self._busy.is_set() or self._stopped:
                return False
            try:
                self._kill(self.pid, signal.SIGSTOP)
            except (ProcessLookupError, PermissionError):
                self._gone = True
                return False
            self._stopped = True
            return True`, more: 6, tokens: 74, seconds: 27, read: 109, reused: 1101, watts: 22, cpu: 62 },
        { limit: 'turn limit', says: '', code: 'answer["content"] = "SIGSTOP, sent by the throttle\'s _pause; SIGCONT lets the server go on."\nanswer["ready"] = True',
          out: '', more: 0, tokens: 39, seconds: 15, read: 61, reused: 1296, watts: 22, cpu: 61 },
      ],
      result: { answer: 'SIGSTOP, sent by the throttle\'s _pause; SIGCONT lets the server go on.', stop: 'turn limit', at_limit: true, turns: 4, blocks: 5, sub_calls: 0,
                seconds: 132, rested: 88, hottest: 62, tokens: { written: 368, read: 1044, reused: 3967 } },
    },
    {
      id: 'ask-5', day: 'Earlier', when: 'Sat', saved: '~/Library/Application Support/pocket-rlm/asks/20261121-190312.json',
      source: { kind: 'folder', name: 'notes', path: '~/Documents/notes', files: 214, chars: 1203551, leftOut: 37 },
      question: 'When did I last write about renewing the lease?',
      adapter: true, pace: 'cool', maxTurns: 12, maxMinutes: 20,
      turns: [
        { says: 'I\'ll look at how the folder is laid out.', code: 'print(len(context))\nprint(context[:400])',
          out: '1203551\n<File>: 2024/01-january.md\n# January\n\n## 3rd\nCalled the plumber about the kitchen tap. He comes on Friday.', more: 4, tokens: 44, seconds: 16, read: 648, reused: 0, watts: 22, cpu: 57 },
        { says: 'Notes by month. I\'ll find the entries that mention the lease.',
          code: R`import re
found = []
for m in re.finditer(r"<File>: (\S+)\n", context):
    end = context.find("<File>: ", m.end())
    text = context[m.end(): end if end > 0 else len(context)]
    if "Lease renewal" in text:
        found.append(m.group(1))
print(len(found), found[-5:])`,
          out: '0 []', more: 0, tokens: 131, seconds: 47, read: 92, reused: 690, watts: 23, cpu: 61 },
        { says: 'Notes by month. I\'ll find the entries that mention the lease renewal.',
          code: R`import re
found = []
for m in re.finditer(r"<File>: (\S+)\n", context):
    end = context.find("<File>: ", m.end())
    text = context[m.end(): end if end > 0 else len(context)]
    if "Lease Renewal" in text:
        found.append(m.group(1))
print(len(found), found[-5:])`,
          out: '0 []', more: 0, tokens: 133, seconds: 48, read: 38, reused: 915, watts: 23, cpu: 63 },
        { says: 'Notes by month. I\'ll find the entries that mention the lease renewal.',
          code: R`import re
found = []
for m in re.finditer(r"<File>: (\S+)\n", context):
    end = context.find("<File>: ", m.end())
    text = context[m.end(): end if end > 0 else len(context)]
    if "Lease renewal" in text:
        found.append(m.group(1))
print(len(found), found[-5:])`,
          out: '0 []', more: 0, tokens: 132, seconds: 48, read: 37, reused: 1088, watts: 23, cpu: 64 },
      ],
      result: { answer: null, stop: 'repeating', at_limit: false, turns: 4, blocks: 4, sub_calls: 0, seconds: 165, rested: 108, hottest: 64,
                tokens: { written: 440, read: 815, reused: 2693 } },
    },
  ];

  // ------------------------------------------------------------------ code: a change to a project, made on a copy

  const PATCH_1 = R`diff --git a/notes/duration.py b/notes/duration.py
--- a/notes/duration.py
+++ b/notes/duration.py
@@ -1,6 +1,17 @@
 """Durations for reminders."""

+import re
+
+UNITS = {"h": 3600, "m": 60, "s": 1}
+PART = re.compile(r"(\d+)([hms])")
+

 def parse_duration(text):
-    """A number of seconds, as an int."""
-    return int(text)
+    """A duration in seconds: "90", "45s", "1h30m"."""
+    text = text.strip().lower()
+    if text.isdigit():
+        return int(text)
+    parts = PART.findall(text)
+    if not parts or "".join(n + unit for n, unit in parts) != text:
+        raise ValueError(f"not a duration: {text!r}")
+    return sum(int(n) * UNITS[unit] for n, unit in parts)
diff --git a/tests/test_duration.py b/tests/test_duration.py
--- a/tests/test_duration.py
+++ b/tests/test_duration.py
@@ -10,3 +10,12 @@
     def test_rejects_words(self):
         with self.assertRaises(ValueError):
             parse_duration("soon")
+
+    def test_units(self):
+        self.assertEqual(parse_duration("45s"), 45)
+        self.assertEqual(parse_duration("2m"), 120)
+        self.assertEqual(parse_duration("1h30m"), 5400)
+
+    def test_rejects_leftovers(self):
+        with self.assertRaises(ValueError):
+            parse_duration("1h30")
`;

  const PATCH_2 = R`diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -8,3 +8,3 @@
 Build the site into a folder:

-    python3 -m sitegen build --out public
+    python3 -m sitegen build --output public
diff --git a/sitegen/cli.py b/sitegen/cli.py
--- a/sitegen/cli.py
+++ b/sitegen/cli.py
@@ -14,5 +14,6 @@
     build = sub.add_parser("build", help="render every page")
-    build.add_argument("--out", default="public", help="folder to write to")
+    build.add_argument("--output", "--out", dest="output", default="public",
+                       help="folder to write to (--out still works)")
     build.add_argument("--drafts", action="store_true", help="include drafts")
     args = parser.parse_args(argv)
-    return render_all(args.out, drafts=args.drafts)
+    return render_all(args.output, drafts=args.drafts)
`;

  const codeRuns = [
    {
      id: 'code-1', day: 'Today', when: '12:41',
      saved: '~/Library/Application Support/pocket-rlm/changes/20261126-124109.json',
      patch: '~/Library/Application Support/pocket-rlm/changes/20261126-124109.patch',
      source: { kind: 'folder', name: 'notes-cli', path: '~/code/notes-cli', files: 5, chars: 3812, leftOut: 2 },
      question: 'Let parse_duration accept durations like 1h30m and 45s, not only a number of seconds. Add tests for it.',
      adapter: false, pace: 'cool', maxTurns: 20, maxMinutes: 30, testCommand: 'pytest',
      turns: [
        { says: 'I\'ll look at the project before changing anything.',
          code: 'print(list_files())\nprint(read_file("notes/duration.py"))\nprint(read_file("tests/test_duration.py"))',
          out: R`['README.md', 'notes/__init__.py', 'notes/cli.py', 'notes/duration.py', 'tests/test_duration.py']
"""Durations for reminders."""


def parse_duration(text):
    """A number of seconds, as an int."""
    return int(text)

import unittest

from notes.duration import parse_duration

`, more: 9, tokens: 58, seconds: 21, read: 1620, reused: 0, watts: 22, cpu: 56 },
        { says: 'The tests as they are, so I know what passes before my change.', code: 'print(run_tests())', tests: 'passed',
          out: 'exit code 0: every test passed\n..                                                                       [100%]\n2 passed in 0.01s', more: 0, tokens: 31, seconds: 12, read: 212, reused: 1672, watts: 22, cpu: 57 },
        { says: '`parse_duration` only handles a plain number. I\'ll rewrite it to read hours, minutes and seconds, and keep the plain number working.',
          code: R`write_file("notes/duration.py", '''"""Durations for reminders."""

import re

UNITS = {"h": 3600, "m": 60, "s": 1}
PART = re.compile(r"(\d+)([hms])")


def parse_duration(text):
    """A duration in seconds: "90", "45s", "1h30m"."""
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    parts = PART.findall(text)
    if not parts:
        raise ValueError(f"not a duration: {text!r}")
    return sum(int(n) * UNITS[unit] for n, unit in parts)
''')
print(run_tests())`, tests: 'passed',
          out: 'exit code 0: every test passed\n..                                                                       [100%]\n2 passed in 0.01s', more: 0, tokens: 214, seconds: 79, read: 64, reused: 1915, watts: 23, cpu: 61 },
        { says: 'Now tests for the new forms, and one for text with something left over.',
          code: R`new_tests = '''
    def test_units(self):
        self.assertEqual(parse_duration("45s"), 45)
        self.assertEqual(parse_duration("2m"), 120)
        self.assertEqual(parse_duration("1h30m"), 5400)

    def test_rejects_leftovers(self):
        with self.assertRaises(ValueError):
            parse_duration("1h30")
'''
old = '            parse_duration("soon")\n'
print(replace_in_file("tests/test_duration.py", old, old + new_tests))
print(run_tests())`, tests: 'failed',
          out: R`changed 1 place in tests/test_duration.py
exit code 1: NOT every test passed
    def test_rejects_leftovers(self):
        with self.assertRaises(ValueError):
>           parse_duration("1h30")
E           AssertionError: ValueError not raised

tests/test_duration.py:21: AssertionError
=========================== short test summary info ============================
FAILED tests/test_duration.py::ParseDuration::test_rejects_leftovers - AssertionError: ValueError not raised
========================= 1 failed, 3 passed in 0.03s ==========================`, more: 0, tokens: 187, seconds: 69, read: 71, reused: 2196, watts: 23, cpu: 63 },
        { says: '`1h30` slips through: the pattern finds `1h` and ignores what is left. The parts have to cover the whole text.',
          code: R`print(replace_in_file("notes/duration.py",
    "    if not parts:\n",
    '    if not parts or "".join(n + unit for n, unit in parts) != text:\n'))
print(run_tests())`, tests: 'passed',
          out: 'changed 1 place in notes/duration.py\nexit code 0: every test passed\n....                                                                     [100%]\n4 passed in 0.02s', more: 0, tokens: 102, seconds: 38, read: 318, reused: 2454, watts: 23, cpu: 64 },
        { says: '', code: 'answer["content"] = "parse_duration now reads hours, minutes and seconds, as in 1h30m, 2m or 45s, as well as a plain number of seconds, and refuses text with anything left over. Two tests were added for it."\nanswer["ready"] = True',
          out: '', more: 0, tokens: 83, seconds: 31, read: 96, reused: 2874, watts: 22, cpu: 63 },
      ],
      result: { answer: 'parse_duration now reads hours, minutes and seconds, as in 1h30m, 2m or 45s, as well as a plain number of seconds, and refuses text with anything left over. Two tests were added for it.',
                stop: 'answered', at_limit: false, turns: 6, blocks: 6, sub_calls: 0, seconds: 250, rested: 166, hottest: 64,
                tokens: { written: 675, read: 2381, reused: 11111 }, tests: 'exit code 0: every test passed', diff: PATCH_1,
                skipped: [], leftOut: [], applied: null },
    },
    {
      id: 'code-2', day: 'Yesterday', when: 'Wed',
      saved: '~/Library/Application Support/pocket-rlm/changes/20261125-190744.json',
      patch: '~/Library/Application Support/pocket-rlm/changes/20261125-190744.patch',
      source: { kind: 'folder', name: 'site-gen', path: '~/code/site-gen', files: 11, chars: 18406, leftOut: 3 },
      question: 'Rename the --out option of the build command to --output, and keep --out working.',
      adapter: false, pace: 'cool', maxTurns: 20, maxMinutes: 30, testCommand: 'python3 -m unittest discover',
      turns: [
        { says: 'I\'ll find where the option is defined and where it is used.',
          code: R`import re
for m in re.finditer(r".*--out\b.*|.*args\.out\b.*", context):
    at = context.rfind("<File>: ", 0, m.start())
    print(context[at + 8: context.find("\n", at)], "|", m.group(0).strip())`,
          out: 'README.md | python3 -m sitegen build --out public\nsitegen/cli.py | build.add_argument("--out", default="public", help="folder to write to")\nsitegen/cli.py | return render_all(args.out, drafts=args.drafts)', more: 0, tokens: 92, seconds: 34, read: 5610, reused: 0, watts: 22, cpu: 58 },
        { says: 'Three places. argparse takes two names for one option, so `--out` can stay as a second name.',
          code: R`print(replace_in_file("sitegen/cli.py",
    '    build.add_argument("--out", default="public", help="folder to write to")\n',
    '    build.add_argument("--output", "--out", dest="output", default="public",\n'
    '                       help="folder to write to (--out still works)")\n'))
print(replace_in_file("sitegen/cli.py", "render_all(args.out,", "render_all(args.output,"))
print(replace_in_file("README.md", "build --out public", "build --output public"))
print(run_tests())`, tests: 'passed',
          out: 'changed 1 place in sitegen/cli.py\nchanged 1 place in sitegen/cli.py\nchanged 1 place in README.md\nexit code 0: every test passed\n.......\n----------------------------------------------------------------------\nRan 7 tests in 0.041s\n\nOK', more: 0, tokens: 176, seconds: 65, read: 140, reused: 5702, watts: 23, cpu: 62 },
        { says: '', code: 'answer["content"] = "The build command\'s option is now --output; --out is kept as a second name for it. The README uses the new name."\nanswer["ready"] = True',
          out: '', more: 0, tokens: 58, seconds: 22, read: 122, reused: 6018, watts: 22, cpu: 61 },
      ],
      result: { answer: 'The build command\'s option is now --output; --out is kept as a second name for it. The README uses the new name.', stop: 'answered', at_limit: false,
                turns: 3, blocks: 3, sub_calls: 0, seconds: 121, rested: 80, hottest: 62, tokens: { written: 326, read: 5872, reused: 11720 },
                tests: 'exit code 0: every test passed', diff: PATCH_2, skipped: [], leftOut: [],
                applied: ['changed README.md', 'changed sitegen/cli.py'] },
    },
    {
      id: 'code-3', day: 'Earlier', when: 'Sat',
      saved: '~/Library/Application Support/pocket-rlm/changes/20261121-221530.json', patch: null,
      source: { kind: 'folder', name: 'tinycsv', path: '~/code/tinycsv', files: 4, chars: 2960, leftOut: 1 },
      question: 'The row counter is off by one when the file ends without a line break. Fix it.',
      adapter: false, pace: 'cool', maxTurns: 3, maxMinutes: 30, testCommand: 'pytest',
      turns: [
        { says: 'I\'ll read the counter first.', code: 'print(list_files())\nprint(read_file("tinycsv/reader.py"))',
          out: '[\'README.md\', \'tests/test_reader.py\', \'tinycsv/__init__.py\', \'tinycsv/reader.py\']\n"""A very small CSV reader."""\n\n\ndef count_rows(path):\n    with open(path, newline="") as f:\n        return f.read().count("\\n")', more: 12, tokens: 47, seconds: 17, read: 1310, reused: 0, watts: 22, cpu: 56 },
        { says: 'It counts line breaks, so a last line without one is missed. I\'ll check what the tests expect.', code: 'print(read_file("tests/test_reader.py"))\nprint(run_tests())', tests: 'passed',
          out: 'import pytest\n\nfrom tinycsv.reader import count_rows\n\n\ndef test_counts_rows(tmp_path):\n    p = tmp_path / "a.csv"\n    p.write_text("a,b\\n1,2\\n")\n    assert count_rows(p) == 2\nexit code 0: every test passed\n1 passed in 0.01s', more: 0, tokens: 63, seconds: 23, read: 388, reused: 1350, watts: 22, cpu: 58 },
        { says: 'The test passes because its file ends with a line break. Before I change the counter I want to see the other callers of `count_rows`.',
          code: R`import re
for m in re.finditer(r".*count_rows.*", context):
    print(m.group(0).strip())`,
          out: 'def count_rows(path):\nfrom tinycsv.reader import count_rows\n    assert count_rows(p) == 2', more: 0, tokens: 71, seconds: 26, read: 104, reused: 1791, watts: 22, cpu: 59 },
      ],
      result: { answer: null, stop: 'turn limit', at_limit: false, turns: 3, blocks: 3, sub_calls: 0, seconds: 66, rested: 44, hottest: 59,
                tokens: { written: 181, read: 1802, reused: 3141 }, tests: null, diff: '', skipped: [], leftOut: [], applied: null },
    },
  ];

  // ------------------------------------------------------------------ the box (bonsai --box-check)

  const box = {
    docker: 'Docker Desktop 4.100.0, engine 29.9.3', image: 'bonsai-box:3f9a1c0d2e7b', checked: '2 minutes ago', seconds: 8,
    given: ['no folder of this Mac', 'no network', 'read-only system', 'the nobody account', '2 cores', '2 GiB of memory', '128 processes', '512 MiB of scratch space, in memory'],
    shared: ['/Users', '/Volumes', '/private', '/tmp', '/var/folders'],
    checks: [
      ['not root', 'runs as user 65534, group 65534'],
      ['no special powers', 'capabilities 0000000000000000 (bounding 0000000000000000), no-new-privileges 1, system-call filter on'],
      ['privileged actions refused', 'become root, mount a filesystem, change the root folder, create a user namespace, load a program into the kernel, change a kernel setting, set the clock, load a kernel module, read kernel messages: all refused'],
      ['stricter filter in force', 'internet, raw-packet and hypervisor sockets, tracing a process, reading another process\'s memory, running a program from memory, io_uring and six more: all refused; local socket pair (needed by Python): works'],
      ['own files read-only', 'writing was tried in every top-level folder; it worked only in /work and /dev/shm (both in memory, gone when the box stops)'],
      ['this machine\'s files are not there', 'none of 9 host folders or 2 test-file paths exist; shared folders mounted: none'],
      ['no network', 'network devices switched on besides the box\'s own loopback: none; routes: 0; and no internet socket can be opened at all'],
      ['limits in force', 'memory 2048 MiB with swap 0, processes 128, CPU 2 cores, scratch 512 MiB'],
      ['process limit holds', 'could start 119 extra processes, then EAGAIN; limit 128'],
      ['disk limit holds', 'the scratch folder was full at 512 MiB (ENOSPC); limit 512 MiB'],
      ['memory limit holds', 'a process holding 1984 MiB was killed when it asked for more; limit 2048 MiB'],
      ['CPU limit holds', '4 busy processes got 2.03 cores between them; limit 2'],
      ['ordinary Python still works', 'threads, subprocesses, process and thread pools, asyncio, temporary files, copying, gzip, sqlite, memory-mapped files, regular expressions, hashing, timers, numpy'],
      ['the pipe to the app works', 'sent a question down the pipe with no network and got back: \'pong from the app\''],
      ['the test program ran to the end', 'exit code 0'],
      ['test files on this machine untouched', '2 files in the home and temporary folders still hold what was written'],
      ['nothing left behind in Docker', 'test boxes still present: 0'],
      ['a runaway program can be stopped', 'an endless loop was stopped from outside in 0.41 s (exit code 137) and its box was removed: yes'],
    ].map(([name, detail]) => ({ name, detail, ok: true })),
  };

  const recentSources = [
    { kind: 'folder', name: 'bonsai', path: '~/Desktop/bonsai/bonsai', files: 26, chars: 278676, leftOut: 1 },
    { kind: 'file', name: 'match.log', path: '~/Downloads/match.log', files: 1, chars: 2281906, leftOut: 0 },
    { kind: 'folder', name: 'notes', path: '~/Documents/notes', files: 214, chars: 1203551, leftOut: 37 },
  ];
  const recentProjects = [
    { kind: 'folder', name: 'notes-cli', path: '~/code/notes-cli', files: 5, chars: 3812, leftOut: 2 },
    { kind: 'folder', name: 'site-gen', path: '~/code/site-gen', files: 11, chars: 18406, leftOut: 3 },
  ];

  // The assistant's places: General, with nothing attached yet, and two projects. The second is read in General too.
  const projects = {
    general: { id: 'general', name: 'General', sources: [] },
    list: [
      { id: 1, name: 'Flat', note: 'Everything about the flat on Bergmannstraße: the lease, the utilities statements, letters from the landlord.', inGeneral: true, sources: [
        { id: 1, kind: 'folder', name: 'flat', path: '~/Documents/flat', files: 37, chars: 214880, leftOut: 12, missing: false },
        { id: 2, kind: 'file', name: 'lease-2022.txt', path: '~/Documents/scans/lease-2022.txt', files: 1, chars: 41206, leftOut: 0, missing: false },
      ] },
      { id: 2, name: 'Tax 2025', note: 'My tax return for 2025. Amounts are in euros.', inGeneral: false, sources: [
        { id: 3, kind: 'folder', name: 'tax-2025', path: '~/Documents/tax-2025', files: 41, chars: 388210, leftOut: 6, missing: false },
        { id: 4, kind: 'file', name: 'acme-10k-2025.txt', path: '~/Documents/filings/acme-10k-2025.txt', files: 1, chars: 2412077, leftOut: 0, missing: false },
        { id: 5, kind: 'folder', name: 'receipts', path: '/Volumes/Backup/receipts', files: 0, chars: 0, leftOut: 0, missing: true },
      ] },
    ],
  };

  return { config, conversations, replies, asks, codeRuns, box, recentSources, recentProjects, projects };
})();
