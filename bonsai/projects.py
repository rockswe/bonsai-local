"""The places the personal assistant answers from: General, and projects.

The assistant answers from files and folders the owner attached. They are attached to one of two
kinds of place:

  General     the assistant's main place. It has attachments of its own, and it also reads the
              projects that are switched on for it ("use in General").
  a project   for one thing: a tax year, a trip, a client. A question asked in a project reads
              that project's attachments and nothing else.

It goes one way. General can read a project; a project never reads General or another project.
A new project is not used in General until the owner switches that on, so that what belongs to
one thing (work, say) does not turn up in answers about everything else by itself.

Nothing is copied. An attachment is a path, and it is read again each time a question is asked,
the way `bonsai ask PATH` reads its file or folder. What the list shows about it (how many files,
how many characters) is what was found when it was last read.

Kept in a small SQLite file of its own, library.db beside pocket.db: the file the personal
agent's library is planned to live in (not built yet).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from . import ask, window

GENERAL = "general"            # how General is named wherever a place is named; a project is named by its number
MAX_PROJECTS = 60
MAX_ATTACHED = 40              # to one place
MAX_NAME = 60
MAX_NOTE = 2000
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"

SCHEMA = """
create table projects (
    id          integer primary key,
    name        text not null,
    note        text not null default '',        -- what the project is about, in the owner's words; given with every question
    in_general  integer not null default 0,      -- General reads this project too
    created_at  text not null
);

create table attachments (
    id          integer primary key,
    project_id  integer references projects(id) on delete cascade,     -- null: attached to General
    path        text not null,
    added_at    text not null,
    kind        text not null,                   -- 'file' or 'folder', as it was when last read
    files       integer not null default 0,      -- text files it held then
    chars       integer not null default 0,
    left_out    integer not null default 0       -- files of a folder that were left out (hidden, binary, linked, large)
);
create index attachments_by_project on attachments(project_id, id);
"""

# What the model is told about the text it is handed. The layout (`<File>: path`, then the file) is the one
# `bonsai ask` uses for a folder, which the adapter was trained with.
FILES_NOTE = ("The context holds the files the owner attached{where}. Each file begins with a line in the format "
              "`<File>: path`, followed by the content of that file.")
PROJECTS_NOTE = " A path that begins with the name of a project belongs to that project. The projects: {names}."
OWNER_NOTE = "The owner's note about this project:\n{note}"


class Refused(ValueError):
    """Something about a place that is not done, and why."""


def path_of(folder: Path) -> Path:
    return folder / "library.db"


class Projects:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()                # the page's requests come on threads of their own
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("pragma foreign_keys = on")
        version = self.db.execute("pragma user_version").fetchone()[0]
        if version == 0:
            self.db.executescript(SCHEMA)
            self.db.execute("pragma user_version = 1")
            self.db.commit()
        elif version != 1:
            self.db.close()
            raise RuntimeError(f"{self.path} was written by a newer version of bonsai (layout {version}; this code knows 1)")

    def close(self) -> None:
        with self._lock:
            self.db.close()

    # ------------------------------------------------------------------ naming a place

    def place(self, named) -> int | None:
        """None for General, or the number of a project that is there. Refuses anything else."""
        if named == GENERAL or named is None:
            return None
        if isinstance(named, bool) or not isinstance(named, int):
            raise Refused("say where: \"general\", or a project by its number")
        with self._lock:
            if self.db.execute("select 1 from projects where id = ?", (named,)).fetchone() is None:
                raise Refused("there is no such project")
        return named

    def name(self, place: int | None) -> str:
        if place is None:
            return "General"
        with self._lock:
            row = self.db.execute("select name from projects where id = ?", (place,)).fetchone()
        return row[0] if row else "A project"

    # ------------------------------------------------------------------ what the window lists

    def _attached(self, place: int | None) -> list[dict]:
        rows = self.db.execute(
            "select id, path, kind, files, chars, left_out from attachments where project_id is ? order by id", (place,)).fetchall()
        out = []
        for id_, path, kind, files, chars, left_out in rows:
            target = Path(path)
            out.append({"id": id_, "kind": kind, "name": target.name or path, "path": window.tilde(path), "files": files,
                        "chars": chars, "leftOut": left_out, "missing": not target.exists()})
        return out

    def listed(self) -> dict:
        """General and every project, each with what is attached to it."""
        with self._lock:
            rows = self.db.execute("select id, name, note, in_general, created_at from projects order by lower(name), id").fetchall()
            return {"general": {"id": GENERAL, "name": "General", "sources": self._attached(None)},
                    "projects": [{"id": id_, "name": name, "note": note, "inGeneral": bool(in_general), "created_at": created,
                                  "sources": self._attached(id_)} for id_, name, note, in_general, created in rows]}

    # ------------------------------------------------------------------ projects

    def _checked_name(self, name, but: int | None = None) -> str:
        if not isinstance(name, str):
            raise Refused("a project needs a name")
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME or any(ord(ch) < 32 or ch in "/\\" for ch in name):
            raise Refused(f"a project's name is one line of at most {MAX_NAME} characters, without a slash")
        if name.lower() == "general":
            raise Refused("General is there already; give the project another name")
        taken = self.db.execute("select id from projects where lower(name) = lower(?)", (name,)).fetchone()
        if taken and taken[0] != but:
            raise Refused(f"there is a project called {name} already")
        return name

    def create(self, name) -> int:
        with self._lock:
            name = self._checked_name(name)
            if self.db.execute("select count(*) from projects").fetchone()[0] >= MAX_PROJECTS:
                raise Refused(f"there are {MAX_PROJECTS} projects already; delete one first")
            made = self.db.execute("insert into projects (name, created_at) values (?, ?)",
                                   (name, datetime.now().strftime(TIME_FORMAT))).lastrowid
            self.db.commit()
            return made

    def rename(self, place, name) -> None:
        with self._lock:
            project = self._project(place)
            self.db.execute("update projects set name = ? where id = ?", (self._checked_name(name, but=project), project))
            self.db.commit()

    def set_note(self, place, note) -> None:
        if not isinstance(note, str) or len(note) > MAX_NOTE:
            raise Refused(f"a project's note is text of at most {MAX_NOTE:,} characters")
        with self._lock:
            self.db.execute("update projects set note = ? where id = ?", (ask.clean(note).strip(), self._project(place)))
            self.db.commit()

    def use_in_general(self, place, on) -> None:
        if not isinstance(on, bool):
            raise Refused("say on: true or on: false")
        with self._lock:
            self.db.execute("update projects set in_general = ? where id = ?", (int(on), self._project(place)))
            self.db.commit()

    def delete(self, place) -> None:
        """Forget a project and what was attached to it. The files themselves are not touched, and neither are the
        questions that were asked in it: those stay in the list of runs."""
        with self._lock:
            self.db.execute("delete from projects where id = ?", (self._project(place),))
            self.db.commit()

    def _project(self, place) -> int:
        project = self.place(place)
        if project is None:
            raise Refused("that can be done to a project, not to General")
        return project

    # ------------------------------------------------------------------ attachments

    def attach(self, place, path: str) -> dict:
        """Attach a file or folder to a place and say what it holds. Attaching what is attached already changes nothing.

        The path is read once here, the way a question would read it, so that what cannot be read
        (no text in it, too large) is refused now and not when a question is asked. Raises ask.Unreadable."""
        project = self.place(place)
        if not isinstance(path, str) or not path.strip():
            raise ask.Unreadable("no file or folder was named")
        target = Path(path.strip()).expanduser().absolute()
        found = described(target)
        with self._lock:
            had = self.db.execute("select id from attachments where project_id is ? and path = ?", (project, str(target))).fetchone()
            if had is None:
                if self.db.execute("select count(*) from attachments where project_id is ?", (project,)).fetchone()[0] >= MAX_ATTACHED:
                    raise Refused(f"{MAX_ATTACHED} files and folders are attached here already; attach their folder, or remove one")
                self.db.execute("insert into attachments (project_id, path, added_at, kind, files, chars, left_out) values (?, ?, ?, ?, ?, ?, ?)",
                                (project, str(target), datetime.now().strftime(TIME_FORMAT), found["kind"], found["files"],
                                 found["chars"], found["leftOut"]))
            else:
                self._note_read(had[0], found)
            self.db.commit()
        return found

    def detach(self, place, attachment) -> None:
        project = self.place(place)
        if isinstance(attachment, bool) or not isinstance(attachment, int):
            raise Refused("say which attachment, by its number")
        with self._lock:
            self.db.execute("delete from attachments where id = ? and project_id is ?", (attachment, project))
            self.db.commit()

    def _note_read(self, attachment: int, found: dict) -> None:
        self.db.execute("update attachments set kind = ?, files = ?, chars = ?, left_out = ? where id = ?",
                        (found["kind"], found["files"], found["chars"], found["leftOut"], attachment))

    # ------------------------------------------------------------------ what a question reads

    def reads(self, place: int | None) -> list[dict]:
        """What a question asked in a place reads, in order: the place's own attachments, and for General those of
        every project switched on for it. Each is {"id", "path", "project"}; `project` is a name, or None for the
        place's own."""
        with self._lock:
            own = [{"id": id_, "path": path, "project": None} for id_, path in self.db.execute(
                "select id, path from attachments where project_id is ? order by id", (place,))]
            if place is not None:
                return own
            others = [{"id": id_, "path": path, "project": name} for id_, path, name in self.db.execute(
                "select a.id, a.path, p.name from attachments a join projects p on p.id = a.project_id "
                "where p.in_general = 1 order by lower(p.name), p.id, a.id")]
            return own + others

    def shown(self, place: int | None) -> dict:
        """A place as the file or folder of a run is shown: its name, and how much it held when last read."""
        with self._lock:
            ids = [r["id"] for r in self.reads(place)]
            files = chars = left = 0
            for id_ in ids:
                f, c, s = self.db.execute("select files, chars, left_out from attachments where id = ?", (id_,)).fetchone()
                files, chars, left = files + f, chars + c, left + s
        return {"kind": "place", "name": self.name(place), "path": "", "files": files, "chars": chars, "leftOut": left,
                "attached": len(ids)}

    def note(self, place: int | None) -> str:
        if place is None:
            return ""
        with self._lock:
            row = self.db.execute("select note from projects where id = ?", (place,)).fetchone()
        return row[0] if row else ""

    def gather(self, place: int | None) -> dict:
        """Read everything a question in this place reads, now.

        Gives {"files": {path as the model sees it: text}, "text", "described", "source", "missing", "projects", "preface"}.
        `missing` names what was attached and is not there any more (or holds no text now): it is left
        out and the rest is read. Raises ask.Unreadable if nothing is left, or if it is too much."""
        files: dict[str, str] = {}
        skipped, missing, projects = 0, [], []
        labels: set[str] = set()
        for read in self.reads(place):
            target = Path(read["path"])
            label = unused((f"{read['project']}/" if read["project"] else "") + (target.name or "files"), labels)
            try:
                if target.is_dir():
                    inner, left = ask.folder_files(target)
                    found = {"kind": "folder", "files": len(inner), "chars": sum(map(len, inner.values())), "leftOut": left}
                    skipped += left
                    for relative, text in inner.items():
                        files[f"{label}/{relative}"] = text
                else:
                    text, _, _ = ask.gather(str(target))
                    found = {"kind": "file", "files": 1, "chars": len(text), "leftOut": 0}
                    files[label] = text
            except ask.Unreadable as e:
                missing.append(f"{window.tilde(target)} ({e})" if target.exists() else window.tilde(target))
                continue
            with self._lock:
                self._note_read(read["id"], found)
                self.db.commit()
            if read["project"] and read["project"] not in projects:
                projects.append(read["project"])
            if sum(map(len, files.values())) > ask.MAX_TOTAL_CHARS:
                raise ask.Unreadable(f"what is attached holds more than {ask.MAX_TOTAL_CHARS:,} characters of text; "
                                     "attach less, or ask in a project")
        name = self.name(place)
        if not files:
            if missing:
                raise ask.Unreadable(f"nothing that is attached to {name} can be read: " + "; ".join(missing[:3]))
            raise ask.Unreadable(f"nothing is attached to {name} yet" if place is not None else
                                 "nothing is attached to General yet, and no project is switched on for it")
        text = ask.as_one_text(files)
        preface = FILES_NOTE.format(where="" if place is None else f" to the project \"{name}\"")
        if projects:
            preface += PROJECTS_NOTE.format(names=", ".join(projects))
        note = self.note(place)
        if note:
            preface += "\n\n" + OWNER_NOTE.format(note=note)
        left = f"; left out {skipped} hidden, binary, linked or large files" if skipped else ""
        gone = f"; {len(missing)} attached but not readable now" if missing else ""
        source = {"kind": "place", "name": name, "path": "", "files": len(files), "chars": len(text), "leftOut": skipped,
                  "attached": len(self.reads(place)) - len(missing)}
        return {"files": files, "text": text, "described": f"{name}, {len(files)} files, {len(text):,} characters{left}{gone}",
                "source": source, "missing": missing, "projects": projects, "preface": preface + "\n\n"}


def described(target: Path) -> dict:
    """What a path holds, read the way a question would read it. Raises ask.Unreadable."""
    if not target.exists():
        raise ask.Unreadable(f"not found: {target}")
    if target.is_dir():
        files, skipped = ask.folder_files(target)
        return {"kind": "folder", "name": target.name or str(target), "path": window.tilde(target), "files": len(files),
                "chars": len(ask.as_one_text(files)), "leftOut": skipped}
    text, _, _ = ask.gather(str(target))
    return {"kind": "file", "name": target.name, "path": window.tilde(target), "files": 1, "chars": len(text), "leftOut": 0}


def unused(label: str, taken: set[str]) -> str:
    """`label`, or `label (2)` and so on if two attachments would be written under one name."""
    out, n = label, 1
    while out in taken:
        n += 1
        out = f"{label} ({n})"
    taken.add(out)
    return out
