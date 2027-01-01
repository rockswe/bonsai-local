"""What the model has read of a conversation, kept on disk.

The model reads a prompt once and keeps what it made of it in memory; the next message then costs
only the reading of what is new. When the model is unloaded (idle, by the owner, for a run, or
because bonsai ends) that is lost, and the whole window is read again before the next reply: about
4 s per 1,000 tokens on the Mac this was built on. llama-server can write what a slot holds to a
file and take it back (`--slot-save-path`, POST /slots/0?action=save and action=restore). This
module looks after those files; bonsai/session.py decides when one is written and when one is used.

One conversation has one reading: `c<id>.bin`, written by llama-server, and `c<id>.json`, a note
written here once the file is whole. The note says what the reading is of (how many characters of
the prompt, and their hash) and under which model file, adapter and server settings it was made. A
reading is used only if all of that still holds and its text is the start of the prompt that comes
next. Anything else is read again from the text, as before, so a reading can be lost, stale or
refused without a reply ever being wrong: the worst case is the wait there was without it.

The files hold the conversation, in the model's own form. They are removed with it: when the
conversation is deleted, when all history is erased, and when keeping is switched off.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import config

KEEP = ("ask", "on", "off")      # [chat] keep_reading: not decided yet, kept, not kept
_OURS = re.compile(r"^c(\d+)\.(?:bin|json)$")
MIN_FREE_MB = 4096               # no reading is written with less room than this left on the disk


def folder() -> Path:
    """Where the readings are, beside the database."""
    return config.app_dir() / "readings"


def keeping(cfg: dict) -> bool:
    """True if the owner has said that readings are kept. Not decided yet counts as no."""
    return cfg["chat"].get("keep_reading") == "on"


def _file(path: str | None) -> list | None:
    """A file as a reading remembers it: its name, size and the time it was last written."""
    if not path:
        return None
    try:
        found = os.stat(path)
    except OSError:
        return [os.path.basename(path), None, None]
    return [os.path.basename(path), found.st_size, found.st_mtime_ns]


def stamp(cfg: dict, model_path: str, adapter_path: str | None) -> dict:
    """What a reading was made under. One made under anything else is not used: another model file or
    adapter reads the same text differently, and server settings can change the layout of the file."""
    return {"model": _file(model_path), "adapter": _file(adapter_path),
            "extra_args": [str(a) for a in cfg["server"].get("extra_args", [])]}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class Readings:
    def __init__(self, where: Path | None = None, max_mb: float = 2048, min_free_mb: float = MIN_FREE_MB):
        self.folder = Path(where) if where is not None else folder()
        self.max_mb = max_mb
        self.min_free_mb = min_free_mb
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ names

    @staticmethod
    def name(conversation_id: int) -> str:
        """The file llama-server is asked to write. It takes a plain name, inside the folder it was started with."""
        return f"c{int(conversation_id)}.bin"

    def _bin(self, conversation_id: int) -> Path:
        return self.folder / self.name(conversation_id)

    def _note(self, conversation_id: int) -> Path:
        return self.folder / f"c{int(conversation_id)}.json"

    def _new(self, conversation_id: int) -> Path:
        """Where a reading is written before it takes the place of the one there is."""
        return self.folder / f"c{int(conversation_id)}.new.bin"

    def ready(self) -> Path:
        """The folder, made if it is not there. Only this user may look into it."""
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.folder, 0o700)
        except OSError:
            pass
        return self.folder

    # ------------------------------------------------------------------ using one

    def note(self, conversation_id: int) -> dict | None:
        """What is noted about a conversation's reading, or None if there is no whole one."""
        try:
            note = json.loads(self._note(conversation_id).read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(note, dict) or not isinstance(note.get("chars"), int) or not self._bin(conversation_id).is_file():
            return None
        return note

    def find(self, conversation_id: int, text: str, made_under: dict) -> dict | None:
        """The note of a reading that can be used for a prompt that starts with `text`, or None.

        It can be used if it was made under the same model, adapter and settings, and what it is a
        reading of is the start of `text`, character for character."""
        note = self.note(conversation_id)
        if note is None or note.get("stamp") != made_under:
            return None
        chars = note["chars"]
        if chars <= 0 or chars > len(text) or note.get("sha256") != digest(text[:chars]):
            return None
        return note

    # ------------------------------------------------------------------ writing one

    def room(self) -> bool:
        """True if the disk has room for another reading."""
        try:
            free = shutil.disk_usage(self.ready()).free
        except OSError:
            return False
        return free >= self.min_free_mb * 1024 * 1024

    def begin(self, conversation_id: int) -> str | None:
        """Before a reading is written: the name to write it under, or None if the disk is too full.

        It is written beside the one there is, under a name of its own, and takes its place only once
        it is whole (see `written`). So a reading that was cut short, because the server stopped
        mid-way, costs nothing: the older one is still there, and still the start of the conversation."""
        with self._lock:
            if not self.room():
                return None
            self._new(conversation_id).unlink(missing_ok=True)
            return self._new(conversation_id).name

    def abandon(self, conversation_id: int) -> None:
        """A reading that was begun did not come to be written whole: what there is of it goes."""
        with self._lock:
            self._new(conversation_id).unlink(missing_ok=True)

    def written(self, conversation_id: int, text: str, made_under: dict, tokens: int | None = None,
                ms: float | None = None) -> dict:
        """After llama-server wrote the file: it takes the old one's place, what it is a reading of is
        noted, and the folder is kept to its size limit."""
        new, path = self._new(conversation_id), self._bin(conversation_id)
        note = {"conversation": int(conversation_id), "chars": len(text), "sha256": digest(text), "stamp": made_under,
                "tokens": tokens, "bytes": new.stat().st_size, "save_ms": ms,
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with self._lock:
            try:
                os.chmod(new, 0o600)
            except OSError:
                pass
            # the old note goes first: between here and the new note the file counts as not there
            self._note(conversation_id).unlink(missing_ok=True)
            os.replace(new, path)
            temp = self._note(conversation_id).with_suffix(".json.new")
            temp.write_text(json.dumps(note))
            os.replace(temp, self._note(conversation_id))
        self.keep_to_size(besides=conversation_id)
        return note

    def keep_to_size(self, besides: int | None = None) -> list[int]:
        """Remove the readings used longest ago until the rest fit in `max_mb`. `besides` goes last."""
        removed = []
        with self._lock:
            found = []
            for path in self.folder.glob("c*.bin"):
                if not _OURS.match(path.name):
                    continue
                try:
                    number = int(path.stem[1:])
                    info = path.stat()
                except (ValueError, OSError):
                    continue
                found.append((number != besides, -info.st_mtime, number, info.st_size))
            total = sum(size for *_, size in found)
            # sorted so that the one just written comes last, and before it the ones used most recently
            for _, _, number, size in sorted(found, reverse=True):
                if total <= self.max_mb * 1024 * 1024:
                    break
                self._remove(number)
                removed.append(number)
                total -= size
        return removed

    def used_now(self, conversation_id: int) -> None:
        """A reading was taken back: it counts as used now, so it is among the last to be removed for room."""
        try:
            os.utime(self._bin(conversation_id))
        except OSError:
            pass

    # ------------------------------------------------------------------ removing them

    def _remove(self, conversation_id: int) -> None:
        for path in (self._note(conversation_id), self._bin(conversation_id), self._new(conversation_id)):
            path.unlink(missing_ok=True)

    def forget(self, conversation_id: int) -> None:
        """Remove one conversation's reading."""
        with self._lock:
            self._remove(conversation_id)

    def forget_all(self) -> None:
        """Remove every reading, and whatever else is in the folder: nothing else belongs there."""
        with self._lock:
            if not self.folder.is_dir():
                return
            for path in self.folder.iterdir():
                try:
                    path.unlink()
                except OSError:
                    pass

    def tidy(self, conversations: set[int]) -> None:
        """Remove what belongs to no conversation that is still stored, and whatever is not one whole
        reading: a file without its note, a note without its file, one that was begun and never finished."""
        with self._lock:
            if not self.folder.is_dir():
                return
            for path in list(self.folder.iterdir()):
                m = _OURS.match(path.name)
                number = int(m.group(1)) if m else None
                whole = number is not None and self._bin(number).is_file() and self._note(number).is_file()
                if number is None or number not in conversations or not whole:
                    try:
                        path.unlink()
                    except OSError:
                        pass

    # ------------------------------------------------------------------ what there is

    def used(self) -> dict:
        """How many readings there are and what they take on the disk."""
        files = bytes_ = 0
        if self.folder.is_dir():
            for path in self.folder.glob("c*.bin"):
                try:
                    bytes_ += path.stat().st_size
                    files += 1
                except OSError:
                    pass
        return {"files": files, "bytes": bytes_}
