"""The store: every message of every conversation, verbatim, plus a log row per turn.

Nothing here is ever summarized, and nothing is deleted unless the owner asks for it (erase_all,
erase_conversation). The live window of a conversation is just "its messages from `window_start`
onward"; trimming moves that pointer and leaves the rows alone. A conversation in the archive is
kept whole and still found by a search; it is only left out of the list of conversations.
"""

from __future__ import annotations

import glob
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA_VERSION = 4

# How a database written by an older version is brought up to date, one step per version.
MIGRATIONS = {
    1: "alter table turns add column adapter text;",     # which trained adapter wrote the reply, if any
    2: "alter table turns add column model text;",       # which model file wrote it, if not the config's first
    # when it was put in the archive, if it is there; and the name it was given, if it was given one
    3: "alter table conversations add column archived_at text;\nalter table conversations add column title text;",
}

SCHEMA = """
create table conversations (
    id            integer primary key,
    started_at    text not null,
    window_start  integer not null default 0,     -- first message id still in the live window
    archived_at   text,                           -- when it was moved to the archive; null while it is in the list
    title         text                            -- the name it was given; null while it goes by its first message
);

create table messages (
    id               integer primary key,
    conversation_id  integer not null references conversations(id),
    role             text not null check (role in ('user', 'assistant')),
    content          text not null,               -- exactly as typed or generated
    created_at       text not null,
    tokens           integer not null default 0,  -- size of this message as written into the prompt
    cut_off          integer not null default 0   -- reply stopped by the token limit or by the user
);
create index messages_by_conversation on messages(conversation_id, id);

create virtual table messages_fts using fts5(
    content, content='messages', content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);
create trigger messages_after_insert after insert on messages begin
    insert into messages_fts(rowid, content) values (new.id, new.content);
end;

create table turns (
    id                    integer primary key,
    conversation_id       integer not null references conversations(id),
    user_message_id       integer not null references messages(id),
    assistant_message_id  integer references messages(id),
    created_at            text not null,
    think                 integer not null default 0,
    prompt_tokens         integer,   -- whole prompt
    read_tokens           integer,   -- part of it the model actually had to read
    reused_tokens         integer,   -- part taken from the cache
    read_ms               real,
    first_token_ms        real,
    reply_tokens          integer,
    reply_ms              real,
    wall_ms               real,
    stop                  text,      -- eos, limit, interrupted
    energy_j              real,
    system_watts          real,
    fan_rpm_max           real,
    cpu_temp_max          real,
    trimmed               integer not null default 0,
    rewarm_tokens         integer,   -- background re-read after a trim
    rewarm_ms             real,
    adapter               text,      -- file name of the trained adapter that was loaded, if any
    model                 text       -- file name of the model, if it was not the config's first (the abliterated one)
);
"""

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
# In a search hit, the words that were looked for stand between these two characters. A message
# that holds one of them itself would at worst have a word shown as found that was not.
SEARCH_MARKS = ("\x02", "\x03")


@dataclass
class Message:
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: datetime
    tokens: int
    cut_off: bool


def _to_text(when: datetime) -> str:
    return when.strftime(TIME_FORMAT)


def _from_text(text: str) -> datetime:
    return datetime.strptime(text, TIME_FORMAT)


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # the background re-read thread writes one log row, so the connection is shared across
        # threads and every operation goes through one lock
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("pragma foreign_keys = on")
        if self.path != ":memory:":
            self.db.execute("pragma journal_mode = wal")
        version = self.db.execute("pragma user_version").fetchone()[0]
        if version == 0:
            self.db.executescript(SCHEMA)
            self.db.execute(f"pragma user_version = {SCHEMA_VERSION}")
            self.db.commit()
        elif version > SCHEMA_VERSION:
            self.db.close()
            raise RuntimeError(f"{self.path} was written by a newer version of bonsai (schema {version}; "
                               f"this code knows {SCHEMA_VERSION})")
        elif version < SCHEMA_VERSION:
            if self.path != ":memory:":
                # a copy of the database as it was, next to it, before its layout is changed
                copy = sqlite3.connect(f"{self.path}.before-v{SCHEMA_VERSION}")
                with copy:
                    self.db.backup(copy)
                copy.close()
            while version < SCHEMA_VERSION:
                self.db.executescript("begin;\n" + MIGRATIONS[version] + f"\npragma user_version = {version + 1};\ncommit;")
                version += 1

    def close(self) -> None:
        with self._lock:
            self.db.close()

    def _write(self, sql: str, params=()) -> int:
        with self._lock:
            cur = self.db.execute(sql, params)
            self.db.commit()
            return cur.lastrowid

    def _one(self, sql: str, params=()):
        with self._lock:
            return self.db.execute(sql, params).fetchone()

    def _all(self, sql: str, params=()) -> list:
        with self._lock:
            return self.db.execute(sql, params).fetchall()

    # ------------------------------------------------------------------ conversations

    def new_conversation(self, when: datetime | None = None) -> int:
        return self._write("insert into conversations(started_at) values (?)", (_to_text(when or datetime.now()),))

    def conversation_to_resume(self, within_minutes: float, now: datetime | None = None) -> int | None:
        """The most recent conversation, if its last message is recent enough."""
        row = self._one("select m.conversation_id, m.created_at from messages m "
                        "join conversations c on c.id = m.conversation_id "
                        "where c.archived_at is null order by m.id desc limit 1")       # not one that was put away
        if not row:
            return None
        if (now or datetime.now()) - _from_text(row[1]) <= timedelta(minutes=within_minutes):
            return row[0]
        return None

    def set_window_start(self, conversation_id: int, message_id: int) -> None:
        self._write("update conversations set window_start = ? where id = ?", (message_id, conversation_id))

    def conversation_ids(self) -> set[int]:
        """Every stored conversation, by its number."""
        return {row[0] for row in self._all("select id from conversations")}

    def has_conversation(self, conversation_id: int) -> bool:
        return self._one("select 1 from conversations where id = ?", (conversation_id,)) is not None

    def conversations(self, limit: int = 200, archived: bool = False) -> list[dict]:
        """The conversations that hold a message, the one written in last first: its id, its first
        message or the name it was given (what a list calls it by), when its last message was written,
        and how many it has.
        Those in the list, or with `archived` those in the archive."""
        rows = self._all(
            f"""select c.id, c.started_at, count(m.id), max(m.id), max(m.created_at),
                       coalesce(c.title, (select content from messages f where f.conversation_id = c.id order by f.id limit 1))
                from conversations c join messages m on m.conversation_id = c.id
                where c.archived_at is {"not null" if archived else "null"}
                group by c.id order by max(m.id) desc limit ?""", (limit,))
        return [{"id": r[0], "started_at": r[1], "messages": r[2], "last_at": r[4], "title": (r[5] or "")[:200]}
                for r in rows]

    def conversations_in_use(self, archived: bool | None = None) -> int:
        """How many conversations hold at least one message: all of them, or only those in the archive
        (`archived` true) or only those in the list (false)."""
        if archived is None:
            return self._one("select count(distinct conversation_id) from messages")[0]
        return self._one(
            f"""select count(*) from conversations c where c.archived_at is {"not null" if archived else "null"}
                and exists (select 1 from messages m where m.conversation_id = c.id)""")[0]

    def set_archived(self, conversation_id: int, on: bool, when: datetime | None = None) -> None:
        """Move a conversation to the archive, or back to the list. Nothing of it is changed."""
        self._write("update conversations set archived_at = ? where id = ?",
                    (_to_text(when or datetime.now()) if on else None, conversation_id))

    def set_title(self, conversation_id: int, title: str) -> None:
        """Give a conversation a name of its own. An empty one takes the name away, and the
        conversation goes by its first message again."""
        title = " ".join(title.split())[:200]
        self._write("update conversations set title = ? where id = ?", (title or None, conversation_id))

    def title(self, conversation_id: int) -> str | None:
        """The name a conversation was given, or None if it was given none."""
        row = self._one("select title from conversations where id = ?", (conversation_id,))
        return row[0] if row else None

    def is_archived(self, conversation_id: int) -> bool:
        return self._one("select 1 from conversations where id = ? and archived_at is not null",
                         (conversation_id,)) is not None

    def search(self, words: str, limit: int = 40) -> dict:
        """Stored messages that hold every word given, the newest first, in any conversation.

        The last word may be the beginning of one, so a search can be made while it is typed. Each
        hit carries a short piece of the message around the words, with the words themselves set
        between the two marks of SEARCH_MARKS. What was typed is never read as the index's own
        query language: every word goes in as a quoted string.
        """
        terms = [w for w in words.split() if any(ch.isalnum() for ch in w)]
        if not terms:
            return {"hits": [], "messages": 0, "conversations": 0}
        quoted = ['"' + t.replace('"', '""') + '"' for t in terms]
        query = " ".join(quoted[:-1] + [quoted[-1] + "*"])
        start, end = SEARCH_MARKS
        with self._lock:
            try:
                total = self.db.execute(
                    "select count(*), count(distinct m.conversation_id) from messages_fts "
                    "join messages m on m.id = messages_fts.rowid where messages_fts match ?", (query,)).fetchone()
                rows = self.db.execute(
                    """select m.id, m.conversation_id, m.role, m.created_at, m.id >= c.window_start,
                              snippet(messages_fts, 0, ?, ?, '…', 18), c.archived_at is not null
                       from messages_fts join messages m on m.id = messages_fts.rowid
                       join conversations c on c.id = m.conversation_id
                       where messages_fts match ? order by m.id desc limit ?""", (start, end, query, limit)).fetchall()
            except sqlite3.OperationalError:
                return {"hits": [], "messages": 0, "conversations": 0}      # nothing the index can look for
        return {"hits": [{"id": r[0], "conversation_id": r[1], "role": r[2], "created_at": r[3],
                          "in_window": bool(r[4]), "piece": r[5], "archived": bool(r[6])} for r in rows],
                "messages": total[0], "conversations": total[1]}

    # ------------------------------------------------------------------ messages

    def add_message(self, conversation_id: int, role: str, content: str, when: datetime,
                    tokens: int = 0, cut_off: bool = False) -> int:
        return self._write(
            "insert into messages(conversation_id, role, content, created_at, tokens, cut_off) values (?,?,?,?,?,?)",
            (conversation_id, role, content, _to_text(when), tokens, int(cut_off)))

    def set_tokens(self, message_id: int, tokens: int) -> None:
        self._write("update messages set tokens = ? where id = ?", (tokens, message_id))

    def window(self, conversation_id: int) -> list[Message]:
        rows = self._all(
            """select m.id, m.conversation_id, m.role, m.content, m.created_at, m.tokens, m.cut_off
               from messages m join conversations c on c.id = m.conversation_id
               where m.conversation_id = ? and m.id >= c.window_start order by m.id""",
            (conversation_id,))
        return [Message(r[0], r[1], r[2], r[3], _from_text(r[4]), r[5], bool(r[6])) for r in rows]

    def conversation_messages(self, conversation_id: int) -> list[dict]:
        """Every message of a conversation, each marked with whether the model still sees it."""
        row = self._one("select window_start from conversations where id = ?", (conversation_id,))
        window_start = row[0] if row else 0
        rows = self._all(
            "select id, role, content, created_at, tokens, cut_off from messages where conversation_id = ? order by id",
            (conversation_id,))
        return [{"id": r[0], "role": r[1], "content": r[2], "created_at": r[3], "tokens": r[4],
                 "cut_off": bool(r[5]), "in_window": r[0] >= window_start} for r in rows]

    def newest_reply(self) -> str | None:
        """The text of the most recent reply in any conversation, or None if there is none."""
        row = self._one("select content from messages where role = 'assistant' order by id desc limit 1")
        return row[0] if row else None

    def reply_stats(self, conversation_id: int) -> dict[int, dict]:
        """The logged numbers for each reply in a conversation, keyed by the reply's message id."""
        names = ("think", "prompt_tokens", "read_tokens", "reused_tokens", "first_token_ms", "reply_tokens",
                 "reply_ms", "wall_ms", "stop", "energy_j", "trimmed", "adapter", "model")
        rows = self._all(
            f"select assistant_message_id, {', '.join(names)} from turns "
            "where conversation_id = ? and assistant_message_id is not null", (conversation_id,))
        return {r[0]: dict(zip(names, r[1:])) for r in rows}

    def erase_all(self) -> None:
        """Delete every conversation, message and log row, and shrink the file so nothing lingers in it.

        With erase_conversation, the only place where stored history is destroyed; only ever called
        on an explicit request.
        """
        with self._lock:
            self.db.execute("delete from turns")
            self.db.execute("delete from messages")
            self.db.execute("delete from conversations")
            self.db.execute("insert into messages_fts(messages_fts) values ('delete-all')")
            self.db.commit()
            self._shrink()
            for copy in self._copies():                   # what the file held before its layout was changed
                for end in ("", "-wal", "-shm"):
                    if os.path.exists(copy + end):
                        os.remove(copy + end)

    def erase_conversation(self, conversation_id: int) -> bool:
        """Delete one conversation with its messages and log rows, and shrink the file as erase_all does,
        so its text is gone from the disk too. False if there is no such conversation.

        Like erase_all, only ever called on an explicit request.
        """
        with self._lock:
            row = self.db.execute("select started_at from conversations where id = ?", (conversation_id,)).fetchone()
            if not row:
                return False
            self.db.execute("delete from turns where conversation_id = ?", (conversation_id,))
            self.db.execute("delete from messages where conversation_id = ?", (conversation_id,))
            self.db.execute("delete from conversations where id = ?", (conversation_id,))
            # The index is written again from the messages that are left. Taking the deleted rows out
            # of it one by one would leave their words in it until it next tidies itself.
            self.db.execute("insert into messages_fts(messages_fts) values ('rebuild')")
            self.db.commit()
            self._shrink()
            for copy in self._copies():
                self._erase_from_copy(copy, conversation_id, row[0])
        return True

    def _copies(self) -> list[str]:
        """The copies of the file that were made before its layout was changed (see __init__). Each
        holds the conversations of its day, so what is erased here has to be erased there too."""
        if self.path == ":memory:":
            return []
        return [p for p in sorted(glob.glob(glob.escape(self.path) + ".before-v*")) if re.search(r"\.before-v\d+$", p)]

    @staticmethod
    def _erase_from_copy(path: str, conversation_id: int, started_at: str) -> None:
        """Take one conversation out of such a copy, if it is in it. A number is given out again once
        its conversation is deleted, so it has to have begun at the same moment as well. A copy that
        cannot be changed is removed: that the text is gone counts for more than the copy does."""
        try:
            db = sqlite3.connect(path)
            try:
                if not db.execute("select 1 from conversations where id = ? and started_at = ?",
                                  (conversation_id, started_at)).fetchone():
                    return
                db.execute("delete from turns where conversation_id = ?", (conversation_id,))
                db.execute("delete from messages where conversation_id = ?", (conversation_id,))
                db.execute("delete from conversations where id = ?", (conversation_id,))
                db.execute("insert into messages_fts(messages_fts) values ('rebuild')")
                db.commit()
                db.execute("vacuum")
                db.execute("pragma wal_checkpoint(truncate)").fetchall()
            finally:
                db.close()
        except sqlite3.Error:
            for end in ("", "-wal", "-shm"):
                if os.path.exists(path + end):
                    os.remove(path + end)

    def _shrink(self) -> None:
        """Rebuild the file without the deleted pages. In write-ahead mode the rebuilt copy lands in
        the side log first, so the log has to be folded back in afterwards; until then the main file
        would still hold the old text."""
        self.db.execute("vacuum")
        if self.path != ":memory:":
            self.db.execute("pragma wal_checkpoint(truncate)").fetchall()

    def message_count(self, conversation_id: int | None = None) -> int:
        if conversation_id is None:
            return self._one("select count(*) from messages")[0]
        return self._one("select count(*) from messages where conversation_id = ?", (conversation_id,))[0]

    def conversation_count(self) -> int:
        return self._one("select count(*) from conversations")[0]

    # ------------------------------------------------------------------ turn log

    TURN_FIELDS = (
        "conversation_id", "user_message_id", "assistant_message_id", "created_at", "think",
        "prompt_tokens", "read_tokens", "reused_tokens", "read_ms", "first_token_ms", "reply_tokens",
        "reply_ms", "wall_ms", "stop", "energy_j", "system_watts", "fan_rpm_max", "cpu_temp_max", "trimmed",
        "adapter", "model",
    )

    def log_turn(self, **fields) -> int:
        unknown = set(fields) - set(self.TURN_FIELDS)
        if unknown:
            raise ValueError(f"unknown turn fields: {sorted(unknown)}")
        if isinstance(fields.get("created_at"), datetime):
            fields["created_at"] = _to_text(fields["created_at"])
        names = list(fields)
        return self._write(
            f"insert into turns({', '.join(names)}) values ({', '.join('?' for _ in names)})",
            [fields[n] for n in names])

    def log_rewarm(self, turn_id: int, tokens: int | None, ms: float | None) -> None:
        self._write("update turns set rewarm_tokens = ?, rewarm_ms = ? where id = ?", (tokens, ms, turn_id))

    def turn_summary(self, since_turn_id: int = 0) -> dict:
        row = self._one(
            """select count(*), avg(first_token_ms), sum(reply_tokens), sum(reply_ms), sum(energy_j),
                      avg(prompt_tokens), max(prompt_tokens), avg(read_tokens), sum(trimmed), max(fan_rpm_max)
               from turns where id > ?""", (since_turn_id,))
        return {
            "turns": row[0], "first_token_ms_avg": row[1], "reply_tokens": row[2] or 0,
            "reply_ms": row[3] or 0.0, "energy_j": row[4], "prompt_tokens_avg": row[5],
            "prompt_tokens_max": row[6], "read_tokens_avg": row[7], "trims": row[8] or 0, "fan_rpm_max": row[9],
        }

    def last_turn_id(self) -> int:
        return self._one("select coalesce(max(id), 0) from turns")[0]
