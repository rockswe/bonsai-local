#!/usr/bin/env python3
"""The long-context test: questions about a library far too long to read, asked with `bonsai ask`.

The paper this project follows says that a small model answers questions about a long text well if
it works on the text through code, in a loop it was trained for. This test asks how far that goes
on an ordinary laptop, for the text a personal assistant meets: one person's chats, mail, notes and
calendar. It measures the loop as it is, so that a change to the loop (a function to search with, a
newly trained adapter) can be measured against the same twenty questions afterwards.

The library is invented (measure/long_library.py): about 580,000 characters in 20 files, in English,
German and Turkish. A sub-call can take about a tenth of it. Its core is the 38 passages of the
reading test, word for word. In that test the model was handed the right six passages and was right
55 times of 57. Here it has to find them.

The questions (measure/questions/long.json):

  15 of the reading test, word for word: what the model answered from six passages, it now has to
     answer from the whole library
   5 that need many places: a sum over twelve bills, every Sunday a game was called off, the first
     time and the last time of something, every book lent to one person

An answer is sorted into three:

  right       the question's own rule accepts it (where the library does not hold the answer: saying so)
  wrong       an answer the rule does not accept
  no answer   the run ended without one: out of time or turns, stopped, or the model lost its way

The rules are patterns, and a pattern can be wrong about a reply it was not written for. So every
answer is printed and saved, and --table FILE --answers lists them to be read.

Cases, the same questions in each: plain (the model without the adapter), adapter, both of them
with the paper's second set of instructions (plain+text, adapter+text), abliterated (the config's
second model file), and plain and adapter with a search() over the library among the loop's tools
(plain+search, adapter+search; see bonsai/finder.py). No adapter was trained with that function.

--find asks the search alone, with no model that writes: each question's own words are searched
for, and the test says at which place the passages that prove the answer come back.

Every run is a real `bonsai ask`: the model server, the box (Docker must be running), and the
pacing. A question gets 5 minutes; when they are over the model is asked for its best answer, and a
run still going after 10 minutes is stopped the way Ctrl-C stops it. The pace is cooler than the
usual one: the model rests 3 seconds for each second worked and is held still above 68 °C, and every
question waits until the machine is cool again. The run ends by itself if macOS reports that memory
is short or if another model server is started beside it, and --out continues a run that stopped.

Twenty questions in one case take two to three hours at that pace. --cases, --only and --limit
choose a part.

Usage:
  python3 measure/long_check.py --verify                  # build the library, check the questions against it; no model
  python3 measure/long_check.py --write DIR               # write the library to DIR, to read it
  python3 measure/long_check.py --cases plain --limit 3   # three questions, to see that it works
  python3 measure/long_check.py --out FILE                # plain and adapter, every question; continues FILE if it is there
  python3 measure/long_check.py --table FILE --answers    # the table of an earlier run, and what was answered
  python3 measure/long_check.py --find                    # the search alone: does it find what proves each answer?
"""

import argparse
import contextlib
import datetime
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measure"))

import ask_set  # noqa: E402
import long_library  # noqa: E402
from read_check import memory_level, model_servers, wait_until_cool  # noqa: E402

QUESTIONS = os.path.join(ROOT, "measure", "questions", "long.json")
READING = os.path.join(ROOT, "measure", "questions", "reading.json")
SEARCHES = os.path.join(ROOT, "measure", "questions", "long_searches.json")
CASES = {"plain": ["--plain"], "adapter": [], "plain+text": ["--plain", "--orchestrate"], "adapter+text": ["--orchestrate"],
         "abliterated": ["--abliterated"], "plain+search": ["--plain", "--search"], "adapter+search": ["--search"]}
FOUND_WITHIN = (5, 10, 20)        # --find counts a question as found if every place that proves it is among this many
MERGE_POOL = 50                   # the usual way of merging two ranked lists looks at this many of each
WAYS = (("words", "by words only"), ("meaning", "by meaning only"), ("merged", "the two ranked lists merged"),
        ("together", "together, as the search does it"))
SEARCHED = (("question", "the question"), ("words", "a few words"), ("name", "a code or a name"))
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December")
AT_A_LIMIT = ("turn limit", "time limit")
HARD_STOP = "hard stop"


# ---------------------------------------------------------------------- the questions

def load_questions(path: str = QUESTIONS) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def written_day(day: datetime.date) -> str:
    return f"{DAYS[day.weekday()]}, {day.day} {MONTHS[day.month - 1]} {day.year}"


def preface(questions: dict) -> str:
    """What stands before every question: whose files these are and what day it is. `bonsai ask` says neither."""
    asked = datetime.datetime.fromisoformat(questions["asked_at"])
    return questions["preface"].format(owner=questions["owner"], today=written_day(asked.date()))


def files_of(library, where: str) -> list:
    """The files a "clear" rule is about: all, chats, mail, calendar, or one path."""
    chats = [chat.file for chat in long_library.CHATS]
    return {"all": list(library.generated), "chats": chats, "mail": [long_library.MAILBOX],
            "calendar": [long_library.CALENDAR]}.get(where, [where])


def misplaced(name: str, passage: dict, library) -> str | None:
    """What is wrong with where a passage stands in the library (None if it stands there as it was written)."""
    text = library.files.get(library.placed.get(name, ""))
    if text is None:
        return f"the passage {name} is not in the library"
    if passage["source"] == "WhatsApp":
        ok = "\n" + passage["text"] + "\n" in "\n" + text              # its lines, with nothing between them
    elif passage["source"] == "Notes":
        ok = text == passage["text"] + "\n"
    elif passage["source"] == "Mail":
        ok = "\n\n" + passage["text"].partition("\n\n")[2] + "\n" in text
    else:
        ok = all(re.search(rf"DTSTART[^\n]*:{e.day:%Y%m%d}[^\n]*\n(DTEND[^\n]*\n)?SUMMARY:{re.escape(long_library.ics_text(e.summary))}\n",
                           text) for e in long_library.passage_events(name, passage))
    return None if ok else f"the passage {name} does not stand in {library.placed[name]} as it was written"


def phone_bills(mailbox: str, year: int) -> list:
    """What each phone bill of a year comes to, in cents, read from the mailbox itself."""
    found = []
    for mail in re.split(r"(?m)^From \S+ \w{3} \w{3} [ \d]\d \d\d:\d\d:\d\d \d{4}\n", mailbox):
        if "\nFrom: Funkwerk Mobil" in "\n" + mail and re.search(rf"(?m)^Subject: Ihre Rechnung für \S+ {year}$", mail):
            total = re.search(r"(?m)^Rechnungsbetrag: (\d+),(\d\d) €$", mail)
            found.append(int(total.group(1)) * 100 + int(total.group(2)))
    return found


def check_phone_total(q: dict, library, questions: dict) -> str | None:
    bills = phone_bills(library.files[long_library.MAILBOX], 2024)
    if len(bills) != 12 or q["answer"] != long_library.euros(sum(bills)):
        return f"the mailbox holds {len(bills)} phone bills of 2024, {long_library.euros(sum(bills))} together; listed: {q['answer']}"
    return None


def check_haircut(q: dict, library, questions: dict) -> str | None:
    asked = datetime.datetime.fromisoformat(questions["asked_at"]).date()
    days = [datetime.datetime.strptime(d, "%Y%m%d").date() for d in
            re.findall(r"DTSTART[^\n]*:(\d{8})T\d+\nDTEND[^\n]*\nSUMMARY:Friseur", library.files[long_library.CALENDAR])]
    last = max(day for day in days if day <= asked)
    if not ask_set.right(q, written_day(last)) or not any(day > asked for day in days):
        return f"the last haircut before the question is asked is on {last}, and one has to come after it"
    return None


def check_called_off(q: dict, library, questions: dict) -> str | None:
    passages = long_library.load_passages()
    sundays = sorted(max(p["quiet"]) for name, p in passages.items() if name.startswith("kick-off-"))
    mine = [day for day in sundays if day.year == 2025]
    if any(day.weekday() != 6 for day in sundays) or sorted(q["proof"]) != sorted(
            name for name, p in passages.items() if name.startswith("kick-off-") and max(p["quiet"]).year == 2025):
        return "a game that was called off is not on a Sunday, or the proof does not name the passages of 2025"
    if len(mine) != len(q["accept"]) or not ask_set.right(q, ", ".join(written_day(day) for day in mine)):
        return f"the Sundays of 2025 in the passages ({', '.join(map(str, mine))}) are not the ones the rule asks for"
    return None


def check_first_climb(q: dict, library, questions: dict) -> str | None:
    first = datetime.date(2024, 6, 15)
    chat = next(c for c in long_library.CHATS if c.thread == "Maya Lindqvist")
    for line in library.generated[chat.file].split("\n"):
        m = long_library.LINE.match(line)
        if m and datetime.datetime.strptime(m.group(1), chat.stamp).date() < first and re.search(r"climb|boulder", line, re.I):
            return f"small talk has the two climbing before the first time: {line}"
    earlier = re.findall(r"DTSTART[^\n]*:(\d{8})[^\n]*\n(?:DTEND[^\n]*\n)?SUMMARY:(?:Klettern|Bouldern)", library.files[long_library.CALENDAR])
    if min(earlier) != f"{first:%Y%m%d}":
        return f"the calendar's first climbing is on {min(earlier)}"
    return None


CHECKS = {"phone-total-2024": check_phone_total, "haircut-last": check_haircut, "football-off-2025": check_called_off,
          "first-climb": check_first_climb}


def problems(questions: dict, library) -> list:
    """What is wrong with the questions as the library stands (an empty list if nothing is).

    For each: its answer passes its own rule and its wrong answers do not; the passages that prove it
    stand in the library as they were written; the lines named as evidence are there; and what must
    not be said anywhere else is not in the small talk or the series."""
    passages = long_library.load_passages()
    with open(READING, encoding="utf-8") as f:
        reading = {q["id"]: q for q in json.load(f)["questions"]}
    found, seen = [], set()
    for q in questions["questions"]:
        i = q["id"]
        if i in seen:
            found.append(f"{i}: two questions share this name")
        seen.add(i)
        if q["kind"] not in questions["kinds"]:
            found.append(f"{i}: no such kind as {q['kind']}")
        if q.get("from") == "reading" and reading.get(i, {}).get("question") != q["question"]:
            found.append(f"{i}: not the reading test's question of that name, word for word")
        try:
            for pattern in q["accept"] + q["reject"] + [e["pattern"] for e in q["evidence"]] + [c["pattern"] for c in q["clear"]]:
                re.compile(pattern)
        except re.error as e:
            found.append(f"{i}: a pattern cannot be read ({e})")
            continue
        if not q["accept"]:
            found.append(f"{i}: no rule for a right answer")
        for answer in [q["answer"]] + q.get("also_right", []):
            if not ask_set.right(q, answer):
                found.append(f"{i}: the right answer {answer!r} does not pass the question's own rule")
        for answer in q.get("wrong", []):
            if ask_set.right(q, answer):
                found.append(f"{i}: the wrong answer {answer!r} passes the question's rule")
        if (q["kind"] == "absent") != (not q["proof"] and not q["evidence"]):
            found.append(f"{i}: only a question of the kind 'absent' has no proof, and it has none")
        for name in q["proof"]:
            if name not in passages:
                found.append(f"{i}: no passage is called {name}")
            elif misplaced(name, passages[name], library):
                found.append(f"{i}: {misplaced(name, passages[name], library)}")
        for e in q["evidence"]:
            if e["file"] not in library.files:
                found.append(f"{i}: the library has no file {e['file']}")
            elif not re.search(e["pattern"], library.files[e["file"]], re.MULTILINE):
                found.append(f"{i}: {e['file']} does not have the lines that prove the answer ({e['pattern']})")
        for c in q["clear"]:
            for file in files_of(library, c["in"]):
                m = re.search(c["pattern"], library.generated.get(file, ""))
                if m:
                    found.append(f"{i}: the small talk or a series in {file} says {m.group(0)!r}, which only a passage may say")
        if i in CHECKS:
            wrong = CHECKS[i](q, library, questions)
            if wrong:
                found.append(f"{i}: {wrong}")
    made_for = questions.get("library") or {}
    if (made_for.get("seed"), made_for.get("scale")) == (library.seed, library.scale) and made_for.get("digest") != library.digest:
        found.append(f"the questions were checked against the library {made_for.get('digest')}, and it is now {library.digest}: "
                     "small talk or a passage has changed. Read what changed, then write the new name into the questions file")
    return found


# ---------------------------------------------------------------------- one run

class HardStop:
    """Ends what runs inside it after `seconds`, the way Ctrl-C would, and remembers that it did."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.fired = False
        self._timer = None

    def _fire(self) -> None:
        self.fired = True
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    def __enter__(self):
        if self.seconds and self.seconds > 0:
            self._timer = threading.Timer(self.seconds, self._fire)
            self._timer.daemon = True
            self._timer.start()
        return self

    def __exit__(self, *exc) -> bool:
        if self._timer:
            self._timer.cancel()
        return False


@contextlib.contextmanager
def paced(rest):
    """`bonsai ask` takes its pace from the config file. Inside this it takes `rest`; the file is not touched."""
    from bonsai import config
    if rest is None:
        yield
        return
    real = config.load

    def load(*args, **kwargs):
        cfg = real(*args, **kwargs)
        cfg["cooling"]["rest"] = rest
        return cfg

    config.load = load
    try:
        yield
    finally:
        config.load = real


def time_split(record: dict) -> dict:
    """Where a run's time went: the main conversation, the sub-calls, and everything else (the box, the code)."""
    calls = record.get("calls") or []
    root = sum(c.get("wall_ms") or 0 for c in calls if c.get("root")) / 1000
    sub = sum(c.get("wall_ms") or 0 for c in calls if not c.get("root")) / 1000
    tokens = record.get("tokens") or {}
    return {"root_seconds": round(root, 1), "sub_seconds": round(sub, 1),
            "other_seconds": round(max(0.0, (record.get("seconds") or 0) - root - sub), 1),
            "root_tokens_read": tokens.get("root_read"), "root_tokens_written": tokens.get("root_written"),
            "sub_tokens_read": (tokens.get("read") or 0) - (tokens.get("root_read") or 0),
            "sub_tokens_written": (tokens.get("written") or 0) - (tokens.get("root_written") or 0),
            "blocks_failed": sum("Traceback (most recent call last)" in (m.get("content") or "")
                                 for m in record.get("history") or [] if m.get("role") == "user")}


def run_one(folder: str, question: dict, case: str, extra: list, show: bool, before: str, hard_seconds: float) -> dict:
    """One question in one case. A run that is still going after `hard_seconds` is stopped and counts as no answer.
    Ctrl-C by hand comes out of here as it went in: a row that says "interrupted", or the interrupt itself."""
    from bonsai import ask, config, finder, server

    asked = {**question, "question": before + question["question"]}
    stop = HardStop(hard_seconds)
    try:
        with stop:
            flags = CASES[case] + ([] if "--search" in CASES[case] else ["--no-search"])
            row = ask_set.run_one(folder, asked, case, extra, show, flags=flags)
    except KeyboardInterrupt:
        if not stop.fired:
            raise
        row = {"id": question["id"], "kind": question["kind"], "case": case, "exit_code": 130}
    if stop.fired and row.get("stop") in (None, "interrupted"):
        row.pop("error", None)
        row.update({"stop": HARD_STOP, "answer": None, "answered": False, "correct": False})
        for key, value in (("turns", 0), ("sub_calls", 0), ("seconds", float(hard_seconds)), ("rested_seconds", None),
                           ("tokens_written", 0), ("tokens_read", 0)):
            row.setdefault(key, value)
        left = server.stop_recorded_server(ask.SERVER_NAME)          # in case the stop came while the server was put away
        if left.startswith("stopped"):
            row["left_behind"] = left
        server.stop_recorded_server(finder.SERVER_NAME)             # and the embedding model's, if the run searched
    if "transcript" in row:
        try:
            with open(config.app_dir() / "asks" / row["transcript"]) as f:
                record = json.load(f)
        except (OSError, ValueError):
            return row
        row.update(time_split(record))
        if record.get("search"):
            row.update({"searches": len(record["search"].get("searches") or []), "search_by": record["search"].get("by")})
    return row


# ---------------------------------------------------------------------- the search alone

def gathered(folder: str) -> str:
    """The library's folder as the one text `bonsai ask` makes of it."""
    from bonsai import ask
    return ask.gather(folder)[0]


def indexed(text: str, rest, hold=None, say=print):
    """(a finder for the text, its embedding model or None, what the index took). The model is left running.

    The text is read by the embedding model once and the index kept, so a later run finds it made.
    `rest` seconds of rest follow each second of that reading (None: none), and `hold()` is called
    after each batch to wait while the machine is warm.
    """
    from bonsai import ask, config, finder
    found = finder.Finder(text, folder=True)
    embedder = ask.embedder_for(config.load())
    if embedder is None:
        say("no embedding model is installed (see [model] embedding in the config): the search goes by words only")
        return found, None, {"passages": len(found.passages), "by": "words"}

    def pause(worked: float) -> None:
        if rest:
            time.sleep(worked * rest)
        if hold:
            hold()

    embedder.start()
    try:
        made = found.learn(embedder, config.app_dir() / "finder", pause,
                           lambda done, of: say(f"   {done:,} of {of:,} passages read", flush=True) if done % 320 == 0 else None)
    except BaseException:
        embedder.stop()
        raise
    return found, embedder, {**made, "by": "meaning and words", "embedder": embedder.name}


def file_starts(text: str, paths) -> dict:
    """Where each file's own text begins in the one text of the folder."""
    starts = {}
    for path in paths:
        head = f"<File>: {path}\n"
        at = ("\n" + text).find("\n" + head)
        if at >= 0:
            starts[path] = at + len(head)
    return starts


def places(q: dict, library, text: str) -> list:
    """Where the text proves a question's answer: (name, start, end) for each place that is needed.

    A question's proof names passages written by hand, and each stands in the library as it was
    written. Two questions are proved by what a series wrote: the twelve phone bills of 2024, and
    the calendar's last haircut before the day the question is asked."""
    passages = long_library.load_passages()
    starts = file_starts(text, library.files)
    found = []
    for name in q["proof"]:
        passage, path = passages[name], library.placed[name]
        body, off = library.files[path], starts[path]
        if passage["source"] == "WhatsApp":
            at = ("\n" + body).find("\n" + passage["text"] + "\n")
            found.append((name, off + at, off + at + len(passage["text"])))
        elif passage["source"] == "Notes":
            found.append((name, off, off + len(body)))
        elif passage["source"] == "Mail":
            inner = passage["text"].partition("\n\n")[2]
            at = body.find("\n\n" + inner + "\n") + 2
            found.append((name, off + at, off + at + len(inner)))
        else:
            for e in long_library.passage_events(name, passage):
                m = re.search(rf"DTSTART[^\n]*:{e.day:%Y%m%d}[^\n]*\n(DTEND[^\n]*\n)?SUMMARY:{re.escape(long_library.ics_text(e.summary))}\n", body)
                found.append((f"{name}, {e.day}", off + m.start(), off + m.end()))
    if q["id"] == "phone-total-2024":
        body, off = library.files[long_library.MAILBOX], starts[long_library.MAILBOX]
        for m in re.finditer(r"(?m)^From: Funkwerk Mobil[^\n]*\n(?:[^\n]+\n)*?Subject: Ihre Rechnung für (\S+) 2024\n", body):
            found.append((f"the bill for {m.group(1)}", off + m.start(), off + m.end()))
    elif not q["proof"]:
        for e in q["evidence"][:1]:
            m = re.search(e["pattern"], library.files[e["file"]], re.MULTILINE)
            found.append((e["pattern"][:40], starts[e["file"]] + m.start(), starts[e["file"]] + m.end()))
    return found


def place_of(order: list, passages: list, start: int, end: int):
    """At which place (1 is first) a ranking has a passage that holds some of text[start:end]; None if it has none."""
    for n, i in enumerate(order, 1):
        if passages[i].start < end and start < passages[i].end:
            return n
    return None


def merged_ranks(by_meaning: list, by_words: list, k: int = 60) -> list:
    """Two ranked lists as one in the usual way (reciprocal rank fusion). Tried here; it is not what the search does."""
    score = {}
    for ranking in (by_meaning[:MERGE_POOL], by_words[:MERGE_POOL]):
        for place, i in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (k + place + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def searched(query: str, needed: list, found) -> list:
    """Where a search for `query` puts each needed place (name, start, end), in each of four ways: by words, by
    meaning, the two lists merged, and together as the search does it (None: not put forward that way)."""
    from bonsai import finder
    scored_words = found.words.ranked(query)
    scored_meaning = []
    if found.meaning is not None:
        scored_meaning = found.meaning.ranked(found.embedder.embed([finder.QUERY_FORM.format(query=query)])[0])
    by_words, by_meaning = [i for i, _ in scored_words], [i for i, _ in scored_meaning]
    ways = {"words": by_words, "meaning": by_meaning if scored_meaning else None,
            "merged": merged_ranks(by_meaning, by_words) if scored_meaning else None,
            "together": [i for i, _ in finder.together(scored_meaning, scored_words)] if scored_meaning else by_words}
    return [{"name": name, **{way: None if order is None else place_of(order, found.passages, a, b)
                              for way, order in ways.items()}} for name, a, b in needed]


def load_searches(path: str = SEARCHES) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def searches_problems(searches: dict, questions: dict, text: str) -> list:
    """What is wrong with the file of searches as the library stands (an empty list if nothing is)."""
    answered = {q["id"] for q in questions["questions"] if q["kind"] != "absent"}
    wrong = [f"{i}: not a question that has an answer in the library" for i in searches["words"] if i not in answered]
    wrong += [f"{i}: no searches of a few words for it" for i in sorted(answered) if not searches["words"].get(i)]
    wrong += [f"{query}: {target!r} stands in {text.count(target)} places of the library, not in one"
              for query, target in searches["names"] if text.count(target) != 1]
    return wrong


def find_rows(questions: dict, library, text: str, found, searches: dict | None = None) -> list:
    """One row for each search, with where it puts each place it should find (see `searched`).

    Every question that has an answer in the library is searched for in its own words. With `searches`
    (the file of them), each is also searched for in a few words, twice, and so is each code or name."""
    rows = []
    for q in questions["questions"]:
        needed = places(q, library, text)
        if not needed:
            continue
        began = time.monotonic()
        rows.append({"id": q["id"], "kind": q["kind"], "searched": "question", "query": q["question"],
                     "places": searched(q["question"], needed, found), "seconds": round(time.monotonic() - began, 3)})
        for query in (searches or {}).get("words", {}).get(q["id"], []):
            rows.append({"id": q["id"], "kind": q["kind"], "searched": "words", "query": query,
                         "places": searched(query, needed, found)})
    for query, target in (searches or {}).get("names", []):
        at = text.find(target)
        rows.append({"id": query, "kind": "name", "searched": "name", "query": query,
                     "places": searched(query, [(target, at, at + len(target))], found)})
    return rows


def found_within(row: dict, n: int, how: str = "together") -> bool:
    """True if every place that proves this question's answer is among the first `n` of a search."""
    return all(place[how] is not None and place[how] <= n for place in row["places"])


def find_table(rows: list, by_meaning: bool) -> str:
    """Where each place came back, and how many questions have all their places among the first 5, 10 and 20."""
    def shown(n):
        return "-" if n is None else str(n)

    rows = [r for r in rows if r.get("searched", "question") == "question"]
    lines = [f"{'question':20s} {'what proves the answer':30s} {'by words':>8s} {'by meaning':>10s} {'together':>8s}"]
    for r in rows:
        for n, place in enumerate(r["places"]):
            lines.append(f"{(r['id'] if n == 0 else ''):20s} {place['name'][:30]:30s} {shown(place['words']):>8s} "
                         f"{shown(place['meaning']):>10s} {shown(place['together']):>8s}")
    lines.append("")
    for how in ("words", "meaning", "together") if by_meaning else ("words",):
        counts = ", ".join(f"{sum(found_within(r, n, how) for r in rows)} among the first {n}" for n in FOUND_WITHIN)
        lines.append(f"questions with every such place found, {how if how == 'together' else 'by ' + how}: {counts} "
                     f"(of {len(rows)})")
    return "\n".join(lines)


def ways_table(rows: list) -> str:
    """Four ways of ranking beside each other: of the searches of each kind, how many have every place they should
    find among the first 5, 10 and 20."""
    kinds = [(key, label, [r for r in rows if r.get("searched", "question") == key]) for key, label in SEARCHED]
    kinds = [(key, f"{label} ({len(mine)})", mine) for key, label, mine in kinds if mine]
    lines = [f"searches with every place they should find among the first {', '.join(map(str, FOUND_WITHIN))}:",
             f"{'':34s} " + " ".join(f"{label:>22s}" for _, label, _ in kinds)]
    for way, said in WAYS:
        cells = [", ".join(str(sum(found_within(r, n, way) for r in mine)) for n in FOUND_WITHIN) for _, _, mine in kinds]
        lines.append(f"{said:34s} " + " ".join(f"{cell:>22s}" for cell in cells))
    return "\n".join(lines)


# ---------------------------------------------------------------------- the table

def mean(rows: list, key: str) -> float:
    return sum(r.get(key) or 0 for r in rows) / len(rows) if rows else 0.0


def table(rows: list, kinds: dict) -> str:
    """One line per case, then right answers by kind of question, then where a question's time went."""
    cases = [c for c in CASES if any(r["case"] == c for r in rows)]
    lines = [f"{'case':14s} {'asked':>5s} {'right':>5s} {'wrong':>5s} {'no answer':>9s} {'at a limit':>10s} {'stopped':>7s} "
             f"{'turns':>5s} {'sub-calls':>9s} {'seconds':>7s} {'at work':>7s}"]
    for case in cases:
        mine = [r for r in rows if r["case"] == case]
        right, answered = sum(bool(r["correct"]) for r in mine), sum(bool(r["answered"]) for r in mine)
        work = [r["seconds"] - r["rested_seconds"] for r in mine if r.get("rested_seconds") is not None]
        lines.append(f"{case:14s} {len(mine):5d} {right:5d} {answered - right:5d} {len(mine) - answered:9d} "
                     f"{sum(r.get('stop') in AT_A_LIMIT for r in mine):10d} {sum(r.get('stop') == HARD_STOP for r in mine):7d} "
                     f"{mean(mine, 'turns'):5.1f} {mean(mine, 'sub_calls'):9.1f} {mean(mine, 'seconds'):7.0f} "
                     f"{(sum(work) / len(work) if work else 0):7.0f}")
    lines += ["", f"{'right, by kind of question':28s} " + " ".join(f"{case:>14s}" for case in cases)]
    for kind in kinds:
        cells = []
        for case in cases:
            mine = [r for r in rows if r["case"] == case and r["kind"] == kind]
            cells.append(f"{sum(bool(r['correct']) for r in mine)} of {len(mine)}" if mine else "-")
        if any(cell != "-" for cell in cells):
            lines.append(f"  {kind:26s} " + " ".join(f"{cell:>14s}" for cell in cells))
    lines += ["", f"{'a question, on average':28s} " + " ".join(f"{case:>14s}" for case in cases)]
    for label, key in (("seconds in the conversation", "root_seconds"), ("seconds in sub-calls", "sub_seconds"),
                       ("seconds in the box and else", "other_seconds"), ("tokens the conversation read", "root_tokens_read"),
                       ("tokens it wrote", "root_tokens_written"), ("tokens the sub-calls read", "sub_tokens_read"),
                       ("blocks that failed", "blocks_failed"), ("searches", "searches")):
        cells = [f"{mean([r for r in rows if r['case'] == case and key in r], key):.1f}" for case in cases]
        lines.append(f"  {label:26s} " + " ".join(f"{cell:>14s}" for cell in cells))
    return "\n".join(lines)


def verdict(row: dict) -> str:
    if row.get("correct"):
        return "right"
    return "wrong" if row.get("answered") else f"no answer ({row.get('stop')})"


def answers(rows: list, questions: dict) -> str:
    """Every answer beside the one expected, to be read by a person."""
    by_id = {q["id"]: q for q in questions["questions"]}
    lines = []
    for r in rows:
        q = by_id.get(r["id"], {})
        lines += [f"{r['case']} {r['id']} ({r['kind']}): {verdict(r)}, {r.get('turns')} turns, {r.get('seconds') or 0:.0f} s",
                  f"   asked:    {q.get('question')}", f"   expected: {q.get('answer')}",
                  f"   answered: {r.get('answer')!r}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------- the whole run

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="build the library, check the questions against it, and stop")
    ap.add_argument("--write", metavar="DIR", help="write the library to this folder and stop")
    ap.add_argument("--table", metavar="FILE", help="print the table of an earlier run, sorted by the rules as they are now")
    ap.add_argument("--answers", action="store_true", help="with --table: list every answer beside the one expected")
    ap.add_argument("--find", action="store_true", help="ask the search alone: where it puts the passages that prove each "
                                                        "answer. No model that writes, and no Docker")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=["plain", "adapter"])
    ap.add_argument("--only", nargs="+", metavar="ID", help="ask only these questions")
    ap.add_argument("--limit", type=int, help="ask only N questions, spread over the kinds (a quick try)")
    ap.add_argument("--out", metavar="FILE", help="write the result file here; if it is there already, continue it")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--scale", type=float, default=1.0, help="how much small talk the library gets (default 1; 0 is none)")
    ap.add_argument("--minutes", type=float, default=5.0, help="a question's time; then the model is asked for its best "
                                                               "answer (default 5)")
    ap.add_argument("--hard-minutes", type=float, default=10.0, help="a run still going after this long is stopped (default 10)")
    ap.add_argument("--turns", type=int, help="most turns a question gets (default: from the config)")
    ap.add_argument("--rest", type=float, default=3.0, help="seconds of rest for each second the model works (default 3)")
    ap.add_argument("--max-temp", type=float, default=68.0, help="hold the model still above this, in Celsius (default 68)")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between two questions, before waiting for a cool "
                                                              "machine (default 10)")
    ap.add_argument("--fast", action="store_true", help="no pacing and no waiting: for a rented machine, not for a laptop")
    ap.add_argument("--show", action="store_true", help="print each run in full, as `bonsai ask` does")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    if args.table:
        with open(args.table) as f:
            rows = json.load(f)["rows"]
        by_id = {q["id"]: q for q in questions["questions"]}
        for r in rows:
            if r["id"] in by_id:
                r["correct"] = ask_set.right(by_id[r["id"]], r.get("answer"))
        print(table(rows, questions["kinds"]))
        if args.answers:
            print("\n" + answers(rows, questions))
        return 0

    wrong = long_library.problems()
    library = None if wrong else long_library.build(args.scale)
    wrong = wrong or problems(questions, library)
    for line in wrong:
        print("not right:", line)
    if wrong:
        return 1
    print(f"the library: {len(library.files)} files, {library.chars:,} characters (scale {library.scale:g}, digest "
          f"{library.digest}); {len(questions['questions'])} questions checked against it")
    if args.write:
        if os.path.exists(args.write) and os.listdir(args.write):
            print(f"{args.write} is not empty; name a folder that is new or empty")
            return 1
        long_library.write(library, args.write)
        print("written to", args.write)
        return 0
    asked = questions["questions"]
    if args.only:
        unknown = set(args.only) - {q["id"] for q in asked}
        if unknown:
            print("no such question:", ", ".join(sorted(unknown)))
            return 1
        asked = [q for q in asked if q["id"] in args.only]
    if args.limit:
        asked = asked[::max(1, len(asked) // args.limit)][:args.limit]
    before = preface(questions)
    if args.verify:
        print("before every question: " + before.strip())
        for q in asked:
            print(f"  {q['id']:20s} {q['kind']:10s} {q['question']}  [{q['answer']}]")
        return 0

    if args.find:
        return find(questions, library, args)

    from bonsai import config
    from bonsai.energy import EnergyMeter
    from bonsai.throttle import Throttle

    options = {"minutes": args.minutes, "hard_minutes": args.hard_minutes, "turns": args.turns, "fast": args.fast,
               "rest": None if args.fast else args.rest, "max_temp": None if args.fast else args.max_temp}
    extra = ["--minutes", f"{args.minutes:g}"]
    if args.turns:
        extra += ["--turns", str(args.turns)]
    extra += ["--fast"] if args.fast else ["--max-temp", f"{args.max_temp:g}"]

    path = args.out or os.path.join(ROOT, "measure", "results", f"long_check-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = []
    noted = {}                        # what an earlier run wrote into the file besides its rows: the search's index
    if os.path.exists(path):
        with open(path) as f:
            earlier = json.load(f)
        if earlier.get("options") != options or earlier.get("library", {}).get("digest") != library.digest:
            print(f"{path} was made with other options or another library ({earlier.get('options')}); name another file, "
                  "or give the options it was made with")
            return 1
        # a run that lost the model server says nothing about the model: it is asked again
        rows = [r for r in earlier["rows"] if r.get("stop") != "model error"]
        noted = {key: earlier[key] for key in ("index",) if key in earlier}
    done = {(r["case"], r["id"]) for r in rows}
    todo = [(case, q) for case in args.cases for q in asked if (case, q["id"]) not in done]
    print(f"{len(todo)} runs to make" + (f", {len(done)} already in {os.path.basename(path)}" if done else ""))
    if not todo:
        print(table(rows, questions["kinds"]))
        return 0

    running = model_servers()
    if running:
        print(f"a model server is already running (process {running[0]}): two copies of the model do not fit in memory "
              "comfortably. Close bonsai, or run `bin/bonsai --stop-server`, and start this again.")
        return 2
    if memory_level() >= 2:
        print("macOS reports that memory is short already; close something and start this again")
        return 2
    meter = EnergyMeter()
    if not args.fast and not meter.start():
        print("macmon is not installed, so the temperature cannot be read; on a laptop this test does not run without it")
        return 2
    cooling = config.load()["cooling"]
    gauge = Throttle(None, meter=meter, max_temp=args.max_temp, max_fan_rpm=cooling["max_fan_rpm"])
    info = {"when": datetime.datetime.now().isoformat(timespec="seconds"), "questions": os.path.relpath(args.questions, ROOT),
            "library": {"files": len(library.files), "chars": library.chars, "scale": library.scale, "seed": library.seed,
                        "digest": library.digest},
            "before_every_question": before, "options": options, "pause": args.pause, **noted}

    def save() -> None:
        with open(path, "w") as f:
            json.dump({**info, "rows": rows}, f, indent=1, ensure_ascii=False)

    home = tempfile.mkdtemp(prefix="bonsai-long-")
    folder = os.path.join(home, "library")
    long_library.write(library, folder)
    print(f"results go to {path}", flush=True)
    stopped = ""
    try:
        if any("--search" in CASES[case] for case, _ in todo):
            # the library is indexed once, before any question's time runs; each run then finds the index made
            def hold() -> None:
                while not args.fast and not gauge.cool_enough(meter.latest()):
                    time.sleep(2.0)

            print("the search's index of the library ...", flush=True)
            _, embedder, info["index"] = indexed(gathered(folder), options["rest"], hold)
            if embedder is not None:
                embedder.stop()
            print(f"   {info['index']}", flush=True)
        with paced(options["rest"]):
            for i, (case, q) in enumerate(todo, 1):
                if model_servers():
                    stopped = "another model server is running"
                    break
                if memory_level() >= 2:
                    time.sleep(15)
                    if memory_level() >= 2:
                        stopped = "macOS reports that memory is short"
                        break
                went_on_at = None if args.fast or i == 1 else round(wait_until_cool(meter, gauge, args.pause), 1)
                print(f"[{i}/{len(todo)}] {case}: {q['id']} ...", flush=True)
                row = run_one(folder, q, case, extra, args.show, before, args.hard_minutes * 60)
                if "error" in row:
                    stopped = f"could not run: {row['error']}"
                    break
                if row["stop"] == "interrupted":
                    stopped = "stopped by hand"
                    break
                reading = meter.latest() or {}
                row.update({"went_on_at": went_on_at, "temp": round(gauge.temperature(reading), 1),
                            "fan_rpm": reading.get("fan_rpm"), "watts": reading.get("system_watts")})
                rows.append(row)
                save()
                print(f"   {verdict(row)}: {str(row['answer'])[:90]!r} (expected {q['answer']!r}); {row['turns']} turns, "
                      f"{row['sub_calls']} sub-calls, {row['seconds']:.0f} s, {row['temp']:.0f} °C", flush=True)
    except KeyboardInterrupt:
        stopped = "stopped by hand"
    finally:
        meter.stop()
        shutil.rmtree(home, ignore_errors=True)
    if rows:
        save()
        print("\n" + table(rows, questions["kinds"]))
        print("saved", path)
    if stopped:
        print(f"ended early: {stopped}. " + ("What was finished is saved, and the same --out continues it." if rows else
                                             "Nothing was asked."))
    return 1 if stopped else 0


def find(questions: dict, library, args) -> int:
    """--find: the search alone, asked for each question's own words."""
    if model_servers():
        print("a model server is already running; close bonsai, or run `bin/bonsai --stop-server`, and start this again")
        return 2
    home = tempfile.mkdtemp(prefix="bonsai-long-")
    folder = os.path.join(home, "library")
    long_library.write(library, folder)
    embedder = None
    try:
        text = gathered(folder)
        searches = load_searches()
        wrong = searches_problems(searches, questions, text)
        for line in wrong:
            print("not right:", line)
        if wrong:
            return 1
        found, embedder, index = indexed(text, None if args.fast else args.rest)
        print(f"the index: {index}")
        rows = find_rows(questions, library, text, found, searches)
    finally:
        if embedder is not None:
            embedder.stop()
        shutil.rmtree(home, ignore_errors=True)
    print(find_table(rows, found.meaning is not None))
    if found.meaning is not None:
        print("\n" + ways_table(rows))
    path = args.out or os.path.join(ROOT, "measure", "results", f"find_check-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"when": datetime.datetime.now().isoformat(timespec="seconds"),
                   "library": {"chars": library.chars, "scale": library.scale, "seed": library.seed, "digest": library.digest},
                   "index": index, "searches": os.path.relpath(SEARCHES, ROOT), "rows": rows}, f, indent=1, ensure_ascii=False)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
