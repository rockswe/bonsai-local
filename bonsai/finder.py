"""Finds the places in a long text that a question is about: the loop's `search()`.

The loop (bonsai/rlm.py) hands the model the text as `context` and lets its code look through it.
Looking by code finds a word. It does not find what is said in other words or in another language,
and printing a long stretch in order to read it costs minutes on a laptop. A run can therefore be
given one more function, `search(query, k)`, in the place the harness keeps for custom tools. It
answers from an index of the text that is made once:

  passages   the text cut into pieces of a few lines, never inside a line
  words      which words each passage holds (the ranking that search engines call BM25)
  meaning    a vector for each passage from a small embedding model, if one is installed

A search ranks the passages both ways and adds the two up. What comes back are the passages
themselves, each under a line that names its file and its place in `context`. The index that is
kept on disk holds positions and numbers, never the text.

Nothing here was trained for: the adapter has never seen this function. It is off unless a run
asks for it (`bonsai ask --search`).
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import json
import math
import operator
import os
import re
import sys
import time
import unicodedata
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .client import ServerError
from .server import Server

MAX_CHARS = 800          # a passage is no longer than this
TARGET_CHARS = 500       # days of a chat and entries of a calendar share a passage up to this ...
MIN_CHARS = 150          # ... but a passage is not ended for that with less than this in it
MAX_K = 20               # the most passages one search gives back
WORDS_WEIGHT = 0.5       # how much holding the query's words adds to a passage's closeness in meaning (see `together`)
LONGER_FROM = 4          # a word of the query this long also counts where the text has a longer form of it ...
LONGER_WEIGHT = 0.5      # ... for this much of a whole word
BATCH = 16               # passages handed to the embedding model at a time
KEPT = 12                # indexes kept on disk; the oldest go when there are more
FORMAT = 1               # of the index file; a change here makes every kept index stale

FILE_LINE = re.compile(r"<File>: (.+)")
# the line that begins a mail in a mailbox file (mbox), and a line that begins with a date, as an exported chat's do
MAIL_START = re.compile(r"From \S+ +\w{3} \w{3} [ \d]\d \d\d:\d\d:\d\d \d{4}")
STAMP = re.compile(r"\[?(\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{2}-\d{2})\b")
WORD = re.compile(r"[^\W_]+")

# How the embedding model is asked for a query's vector: the form its makers give for a search
# (Qwen3-Embedding's model card). A passage is embedded as it is.
QUERY_FORM = ("Instruct: Given a question or a few words, retrieve the passages that answer it or are about it\n"
              "Query:{query}")


# ---------------------------------------------------------------------- passages

@dataclass(frozen=True)
class Passage:
    start: int
    end: int             # text[start:end] is the passage
    file: str = ""       # the file it is from, in a folder's text


def passages(text: str, folder: bool = False, max_chars: int = MAX_CHARS, target: int = TARGET_CHARS,
             min_chars: int = MIN_CHARS) -> list[Passage]:
    """The text as passages, in order: (start, end, file) with text[start:end] the passage.

    A passage is whole lines, and it keeps together what belongs together where it can:

      - a new file (`<File>: path`, in a folder's text) and a new mail always begin a passage
      - a day of a chat and an entry of a calendar are kept whole, and short ones share a passage
        up to `target` characters, so a day that says something stands by itself
      - a mail, or the paragraphs of a note, share a passage up to `max_chars`, and a longer one is
        cut at an empty line or a heading before it is cut anywhere else

    No passage is longer than `max_chars`. A single line that is longer is cut into pieces of that
    length. A passage is not ended for `target` when that would leave fewer than `min_chars` in it.
    """
    found: list[Passage] = []
    file, start, end = "", None, 0
    part = weak = None       # where the passage could be cut: (where its last day or paragraph begins, where the one before ends)
    day, gap = None, False

    def close(upto: int | None = None, go_on: int | None = None) -> None:
        """End the passage being gathered, at `upto` if given, and begin the next one at `go_on`."""
        nonlocal start, part, weak
        ends = end if upto is None else upto
        if start is not None and text[start:ends].strip():
            found.append(Passage(start, ends, file))
        start, part = go_on, None
        if go_on is None or (weak is not None and weak[0] <= go_on):
            weak = None

    at, total = 0, len(text)
    while at <= total:
        newline = text.find("\n", at)
        stop = total if newline < 0 else newline
        line = text[at:stop]
        header = FILE_LINE.fullmatch(line) if folder else None
        if header:
            close()
            file, day, gap = header.group(1), None, False
        elif not line.strip():
            gap = True
        elif stop - at > max_chars:
            close()
            found.extend(Passage(a, min(a + max_chars, stop), file) for a in range(at, stop, max_chars))
            gap = False
        else:
            stamp = STAMP.match(line)
            today = stamp.group(1) if stamp else None
            new_part = line.startswith("BEGIN:VEVENT") or bool(today and day and today != day)
            if start is not None and MAIL_START.fullmatch(line):
                close()
            elif start is not None:
                if new_part or gap or line.startswith("#"):
                    weak = (at, end)                  # noted before the line is added: `end` is the line before
                    if new_part:
                        part = weak
                while start is not None:
                    size = stop - start
                    if size > target and part and part[0] > start and part[1] - start >= min_chars:
                        close(part[1], part[0])
                    elif size > max_chars and weak and weak[0] > start:
                        close(weak[1], weak[0])
                    elif size > max_chars:
                        close()                       # nowhere better to cut: the passage ends before this line
                    else:
                        break
            if start is None:
                start, part, weak = at, None, None
            end, gap = stop, False
            day = today or day
        if newline < 0:
            break
        at = newline + 1
    close()
    return found


# ---------------------------------------------------------------------- by words

def fold(text: str) -> str:
    """Lower case with the accents taken off, so that tomas finds Tomás and izmir finds İzmir."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch)).replace("ı", "i")


def words_of(text: str) -> list[str]:
    return WORD.findall(fold(text))


class Words:
    """Which passages hold the words of a query, the rarer the word the more it counts (BM25)."""

    K1, B = 1.5, 0.75

    def __init__(self, texts: list[str]):
        self.count = len(texts)
        self.lengths: list[int] = []
        self.holding: dict[str, list[tuple[int, int]]] = {}      # word -> (passage, how often)
        for i, text in enumerate(texts):
            counted = Counter(words_of(text))
            self.lengths.append(sum(counted.values()))
            for word, n in counted.items():
                self.holding.setdefault(word, []).append((i, n))
        self.mean_length = (sum(self.lengths) / self.count) if self.count else 0.0
        self.vocabulary = sorted(self.holding)

    def longer_forms(self, word: str, most: int = 30) -> list[str]:
        """Words of the text that begin with `word` and go on: tedavi finds tedaviye."""
        if len(word) < LONGER_FROM:
            return []
        i = bisect.bisect_right(self.vocabulary, word)
        found = []
        while i < len(self.vocabulary) and self.vocabulary[i].startswith(word) and len(found) < most:
            found.append(self.vocabulary[i])
            i += 1
        return found

    def ranked(self, query: str, most: int | None = None) -> list[tuple[int, float]]:
        """(passage, score), best first, for the passages that hold a word of the query (the first `most`, if given).

        The score says how much of the query's words a passage holds, a rare word counting for more
        than a common one. It runs from 0 towards 1: about three quarters for a passage of the usual
        length that has every word of the query once, more if it says them more often. A word of
        the query that the text has nowhere counts as the rarest of all, so where the text does
        not use the query's words, no passage scores high."""
        scores: dict[int, float] = defaultdict(float)
        whole = 0.0
        for word in dict.fromkeys(words_of(query)):
            often: dict[int, float] = defaultdict(float)
            for i, n in self.holding.get(word, ()):
                often[i] += n
            for longer in self.longer_forms(word):
                for i, n in self.holding[longer]:
                    often[i] += LONGER_WEIGHT * n
            rarity = math.log(1.0 + (self.count - len(often) + 0.5) / (len(often) + 0.5))
            whole += rarity
            for i, n in often.items():
                room = self.K1 * (1.0 - self.B + self.B * self.lengths[i] / (self.mean_length or 1.0))
                scores[i] += rarity * n * (self.K1 + 1.0) / (n + room)
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(i, math.tanh(score / whole)) for i, score in (best[:most] if most else best)]


# ---------------------------------------------------------------------- by meaning

class Meaning:
    """A vector for each passage, each of length one, so that a product of two says how alike they are."""

    def __init__(self, dims: int, values: array):
        self.dims, self.values = dims, values
        self.count = len(values) // dims if dims else 0

    def ranked(self, vector: list[float], most: int | None = None) -> list[tuple[int, float]]:
        """(passage, how close it is to `vector`), closest first: every passage, or the first `most`."""
        d, values = self.dims, self.values
        if len(vector) != d:
            raise ValueError(f"the query's vector has {len(vector)} numbers and the index has {d}")
        scores = sorted(((i, sum(map(operator.mul, vector, values[i * d:(i + 1) * d]))) for i in range(self.count)),
                        key=lambda kv: (-kv[1], kv[0]))
        return scores[:most] if most else scores


def together(by_meaning: list[tuple[int, float]], by_words: list[tuple[int, float]],
             weight: float = WORDS_WEIGHT) -> list[tuple[int, float]]:
    """The two rankings as one: (passage, score), best first.

    A passage's score is its closeness to the query in meaning, plus a bonus for the query's words
    it holds: `weight` times the square of what Words.ranked gives it. Squared, so that the bonus
    counts where a passage holds nearly all the rare words of the query, as with a name or a code,
    and hardly at all where it shares a common word or two. A passage in another language than the
    query, which shares no word with it, is ranked by its meaning alone.

    The weight was chosen on 68 searches over the long-context test's library (questions, a few
    words, and codes; see docs/results.md). It is one invented library."""
    score = dict(by_meaning)
    for i, held in by_words:
        score[i] = score.get(i, 0.0) + weight * held * held
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


# ---------------------------------------------------------------------- the index on disk

def index_key(text: str, folder: bool, embedder: str) -> str:
    """The name an index is kept under: it changes with the text, with how it is cut, and with the model."""
    said = (f"{FORMAT}|{MAX_CHARS}|{TARGET_CHARS}|{MIN_CHARS}|{int(folder)}|{embedder}|"
            f"{hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()}")
    return hashlib.sha256(said.encode()).hexdigest()[:32]


def load_vectors(path: Path, count: int) -> tuple[int, array] | None:
    """(numbers per passage, all of them) from a kept index, or None if it is not there or not for `count` passages."""
    try:
        with open(path, "rb") as f:
            head = json.loads(f.readline())
            values = array("f")
            values.frombytes(f.read())
    except (OSError, ValueError):
        return None
    dims = head.get("dims")
    if (head.get("format") != FORMAT or head.get("count") != count or head.get("byteorder") != sys.byteorder
            or not isinstance(dims, int) or dims <= 0 or len(values) != count * dims):
        return None
    return dims, values


def save_vectors(path: Path, dims: int, values: array, embedder: str) -> None:
    """Keep an index: one line that says what it is, then the numbers. The text is not in it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".new")
    with open(temp, "wb") as f:
        f.write(json.dumps({"format": FORMAT, "dims": dims, "count": len(values) // dims, "embedder": embedder,
                            "byteorder": sys.byteorder}).encode() + b"\n")
        values.tofile(f)
    os.replace(temp, path)
    kept = sorted(path.parent.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in kept[KEPT:]:
        try:
            old.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------- the finder

class Finder:
    """A text, cut into passages and ready to be searched: by words at once, by meaning after `learn`."""

    def __init__(self, text: str, folder: bool = False):
        self.text, self.folder = text, folder
        self.passages = passages(text, folder)
        self.words = Words([self.indexed(p) for p in self.passages])
        self.meaning: Meaning | None = None
        self.embedder = None
        self.log: list[dict] = []            # every search of a run: what was asked and what came back

    def indexed(self, p: Passage) -> str:
        """What a passage is indexed as: its file's name counts as part of it."""
        body = self.text[p.start:p.end]
        return f"{p.file}\n{body}" if p.file else body

    def shown(self, p: Passage) -> str:
        """A passage as a search gives it back: a line that names its file and place, then its lines."""
        where = f"context[{p.start}:{p.end}]"
        return f"[{p.file}, {where}]\n{self.text[p.start:p.end]}" if p.file else f"[{where}]\n{self.text[p.start:p.end]}"

    def learn(self, embedder, cache: Path | None = None, pause=None, progress=None) -> dict:
        """Give every passage its vector: from the kept index if this text was indexed before, else from the model.

        `embedder` has embed(texts) -> vectors and a `name`. `pause(seconds_worked)` is called after
        each batch, to rest the machine; `progress(done, of)` to say how far it is. Returns what it took.
        """
        self.embedder = embedder
        path = cache / f"{index_key(self.text, self.folder, embedder.name)}.index" if cache else None
        started = time.monotonic()
        kept = load_vectors(path, len(self.passages)) if path else None
        if kept:
            self.meaning = Meaning(*kept)
            return {"passages": len(self.passages), "kept": True, "seconds": round(time.monotonic() - started, 2)}
        texts = [self.indexed(p) for p in self.passages]
        values, dims, worked = array("f"), 0, 0.0
        for at in range(0, len(texts), BATCH):
            began = time.monotonic()
            vectors = embedder.embed(texts[at:at + BATCH])
            took = time.monotonic() - began
            worked += took
            for vector in vectors:
                if dims and len(vector) != dims:
                    raise ValueError("the embedding model gave vectors of different lengths")
                dims = len(vector)
                values.extend(vector)
            if progress:
                progress(min(at + BATCH, len(texts)), len(texts))
            if pause:
                pause(took)
        self.meaning = Meaning(dims, values) if dims else None
        if path and dims:
            save_vectors(path, dims, values, embedder.name)
        return {"passages": len(self.passages), "kept": False, "seconds": round(time.monotonic() - started, 1),
                "worked_seconds": round(worked, 1)}

    def order(self, query: str) -> tuple[list[int], str]:
        """(the passages a query finds, best first; how they were found: "meaning and words" or "words")."""
        by_words = self.words.ranked(query)
        if self.meaning is None or self.embedder is None:
            return [i for i, _ in by_words], "words"
        try:
            vector = self.embedder.embed([QUERY_FORM.format(query=query)])[0]
        except Exception:  # noqa: BLE001 - the embedding model went away: the words still answer
            return [i for i, _ in by_words], "words"
        return [i for i, _ in together(self.meaning.ranked(vector), by_words)], "meaning and words"

    def search(self, query: str, k: int = 5) -> list[str]:
        """The `k` passages that match `query` best, each as shown() gives it."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search(query, k=5) takes the words to look for as its first value")
        if isinstance(k, float) and k.is_integer():
            k = int(k)
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError("search(query, k=5) takes a whole number as k")
        k = max(1, min(k, MAX_K))
        started = time.monotonic()
        found, how = self.order(query)
        found = found[:k]
        self.log.append({"query": query[:500], "k": k, "by": how, "seconds": round(time.monotonic() - started, 3),
                         "found": [[self.passages[i].start, self.passages[i].end] for i in found]})
        return [self.shown(self.passages[i]) for i in found]

    def described(self) -> str:
        """The line about `search` that the system prompt lists among the custom tools."""
        how = ("by meaning as well as by words, so the query may use other words or another language than the text"
               if self.meaning is not None else "by the words in it")
        return (f"search(query: str, k: int = 5) -> list[str]: the k passages of `context` that match `query` best, found "
                f"{how}. A passage is a few lines and begins with a line that names its file and its place, "
                "`context[start:end]`. Use it to find where something is said instead of printing long stretches of "
                "`context`: `for p in search(\"...\"): print(p)`, then read around a hit by slicing `context`. "
                f"Something said in many places takes several searches or a larger k ({MAX_K} at most).")

    def tools(self) -> dict[str, dict]:
        """What rlm.run takes as `tools`: the one function, its line for the system prompt, and
        how its result is printed, for the note to a block that called it and printed nothing."""
        return {"search": {"tool": self.search, "description": self.described(),
                           "to_print": 'for p in search("..."): print(p)'}}


# ---------------------------------------------------------------------- the embedding model

SLOTS, SLOT_TOKENS = 2, 1024     # the embedding server: two texts at a time, each of at most this many tokens
SERVER_NAME = "finder-server"


def embedding_file(cfg: dict) -> str | None:
    """The embedding model named in the config, if the file is there."""
    path = cfg["model"].get("embedding")
    return path if path and os.path.exists(path) else None


class EmbedServer:
    """The embedding model on a model server of its own (llama.cpp), for as long as a run searches."""

    def __init__(self, cfg: dict):
        self.path = embedding_file(cfg) or ""
        own = copy.deepcopy(cfg)
        own["model"].update({"path": self.path, "adapter": "", "abliterated": ""})
        own["server"].update({"port": cfg["ask"]["search_port"], "context": SLOTS * SLOT_TOKENS, "drafting": "none",
                              "sleep_idle_seconds": -1, "checkpoints": 0, "cache_ram_mb": 0,
                              "extra_args": ["--embedding", "--pooling", "last", "-b", str(SLOT_TOKENS),
                                             "-ub", str(SLOT_TOKENS), "-np", str(SLOTS)]})
        self.server = Server(own, name=SERVER_NAME)

    @property
    def name(self) -> str:
        """Which model made a vector: an index made with one model is not searched with another."""
        return f"{os.path.basename(self.path)}:{os.path.getsize(self.path)}"

    def start(self) -> None:
        self.server.ensure()

    def stop(self) -> None:
        self.server.stop()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector for each text. A text the server will not take whole is cut shorter until it does."""
        try:
            return self.server.client.embeddings(texts)
        except ServerError:
            if len(texts) > 1:
                return [self.embed([text])[0] for text in texts]
            if len(texts[0]) <= 200:
                raise
            return self.embed([texts[0][: len(texts[0]) // 2]])
