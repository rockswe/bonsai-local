#!/usr/bin/env python3
"""The invented long library of the long-context test: one person's chats, mail, notes and calendar.

measure/long_check.py asks `bonsai ask` questions about a folder that is far too long to read. This
file makes that folder. Nobody in it exists.

It is put together from three things:

  passages     written by hand: the 38 of the reading test (measure/questions/reading_passages.txt),
               word for word, and more of the same kind (long_passages.txt). Every question is about
               these.
  small talk   short exchanges (long_chatter.txt) drawn from a fixed seed to fill the months between
               the passages, as a real chat is mostly filled. None of it touches what is asked.
  series       what arrives by itself: a phone bill every month, a parcel now and then, the notes of
               a weekly meeting, and the appointments that repeat in a calendar.

The folder is the kind an owner could attach today, with nothing imported or cut up:

  WhatsApp/<chat>.txt    six exported chats, each in the date format of its passages
  Mail/Inbox.mbox        one mailbox file
  Notes/...              notes, as files in folders
  Calendar/Deniz.ics     one calendar

The same seed and scale give the same folder, to the character, and `digest` names it.

  python3 measure/long_library.py                # what it holds: files and sizes
  python3 measure/long_library.py DIR            # write it to DIR, to read it
  python3 measure/long_library.py --scale 0 DIR  # the passages and the series only, without small talk
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import email.utils
import hashlib
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS = os.path.join(ROOT, "measure", "questions")
PASSAGE_FILES = ("reading_passages.txt", "long_passages.txt")
CHATTER = "long_chatter.txt"

OWNER = "Deniz Arman"
SEED = 7
FIRST_DAY = datetime.date(2024, 1, 1)
LAST_DAY = datetime.date(2025, 9, 19)             # the day before the questions are asked
AWAY = (datetime.date(2025, 7, 18), datetime.date(2025, 8, 2))      # the owner's trip to Izmir, from the passages
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MONATE = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November",
          "Dezember")


@dataclasses.dataclass(frozen=True)
class Chat:
    thread: str                    # as the passages name it
    file: str                      # where its export lies in the folder
    stamp: str                     # how its export writes the time of a line
    others: tuple                  # everyone in it but the owner, as the export names them
    rate: float                    # exchanges of small talk a day, on average
    hours: tuple                   # between which hours of the day they begin
    opening: str                   # the line an export begins with
    local: bool = False            # people the owner lives or plays with: while away he writes nothing that needs him there
    family: bool = False           # the people he is away to see: no small talk while he is with them


ENCRYPTED_EN = ("Messages and calls are end-to-end encrypted. No one outside of this chat, not even WhatsApp, can read "
                "or listen to them.")
ENCRYPTED_DE = ("Nachrichten und Anrufe sind Ende-zu-Ende-verschlüsselt. Niemand außerhalb dieses Chats kann sie lesen "
                "oder anhören, nicht einmal WhatsApp.")
ENCRYPTED_TR = ("Mesajlar ve aramalar uçtan uca şifrelidir. Bu sohbetin dışında bulunan hiç kimse, WhatsApp da dahil "
                "olmak üzere, bunları okuyamaz ve dinleyemez.")

CHATS = (
    Chat("Maya Lindqvist", "WhatsApp/Maya Lindqvist.txt", "%d/%m/%Y, %H:%M:%S", ("Maya Lindqvist",), 1.6, (8, 23),
         "Maya Lindqvist: " + ENCRYPTED_EN),
    Chat("Tomás Rivera", "WhatsApp/Tomás Rivera.txt", "%d/%m/%Y, %H:%M:%S", ("Tomás Rivera",), 0.9, (8, 19),
         "Tomás Rivera: " + ENCRYPTED_EN),
    Chat("Elif", "WhatsApp/Elif.txt", "%d.%m.%Y %H:%M:%S", ("Elif",), 1.0, (9, 24), "Elif: " + ENCRYPTED_TR, family=True),
    Chat("Anne", "WhatsApp/Anne.txt", "%d.%m.%Y %H:%M:%S", ("Anne",), 0.9, (7, 22), "Anne: " + ENCRYPTED_TR, family=True),
    Chat("WG Bergmannstraße (group)", "WhatsApp/WG Bergmannstraße.txt", "%d.%m.%y, %H:%M:%S", ("Lena", "Paul"), 1.5,
         (7, 23), "WG Bergmannstraße: " + ENCRYPTED_DE, local=True),
    Chat("Sonntagskicker (group)", "WhatsApp/Sonntagskicker.txt", "%d.%m.%y, %H:%M:%S",
         ("Karim", "Jonas", "Mirela", "Sven", "Okan", "Paul"), 0.9, (9, 22), "Sonntagskicker: " + ENCRYPTED_DE, local=True),
)
# Days on which a chat gets no small talk around a passage of the reading test. (A passage of long_passages.txt says
# so itself, with a "quiet:" line; the reading test's file is left as it was.) On these the owner has just said that
# he comes on Sunday, or the game is at another hour than every other week.
ALSO_QUIET = {"football-usual": "2025-02-28..2025-03-02", "football-march-9": "2025-03-06..2025-03-09"}
MAILBOX = "Mail/Inbox.mbox"
CALENDAR = "Calendar/Deniz.ics"
NOTES = "Notes/"


# ---------------------------------------------------------------------- what is written by hand

def days_of(text: str) -> set:
    """The days a "quiet:" line names: single days and first..last, with commas between."""
    days = set()
    for part in filter(None, (p.strip() for p in text.split(","))):
        first, _, last = part.partition("..")
        day, end = datetime.date.fromisoformat(first), datetime.date.fromisoformat(last or first)
        while day <= end:
            days.add(day)
            day += datetime.timedelta(days=1)
    return days


def load_passages(names: tuple = PASSAGE_FILES) -> dict:
    """Every passage by name: where it is from, its day, its text, and the days its chat stays quiet."""
    passages = {}
    for file in names:
        with open(os.path.join(QUESTIONS, file), encoding="utf-8") as f:
            blocks = f.read().split("\n=== ")[1:]              # what stands before the first passage is a note
        for block in blocks:
            head, _, text = block.partition("\n---\n")
            lines = head.split("\n")
            name = lines[0].strip()
            fields = dict(line.split(": ", 1) for line in lines[1:] if line.strip())
            if name in passages:
                raise ValueError(f"two passages are called {name}")
            passages[name] = {"source": fields["source"], "thread": fields["thread"], "people": fields["people"],
                              "date": datetime.date.fromisoformat(fields["date"]),
                              "quiet": days_of(fields.get("quiet", "")) | days_of(ALSO_QUIET.get(name, "")),
                              "text": text.strip("\n"), "from": file}
    return passages


@dataclasses.dataclass
class Template:
    """One exchange of small talk, and when it may be used."""
    title: str
    lines: list = dataclasses.field(default_factory=list)      # (there half of the time, who, text)
    weight: float = 1.0
    first: datetime.date | None = None
    last: datetime.date | None = None
    days: frozenset | None = None                              # weekdays, Monday is 0
    months: frozenset | None = None
    hours: tuple | None = None                                 # it begins from the first of these hours and before the second
    here: bool = False                                         # not while the owner is away
    often: bool = False                                        # said all the time: its opening line may come back soon

    def at(self, hour: int) -> bool:
        return self.hours is None or self.hours[0] <= hour < self.hours[1]

    def fits(self, day: datetime.date, chat: Chat) -> bool:
        if (self.first and day < self.first) or (self.last and day > self.last):
            return False
        if self.days is not None and day.weekday() not in self.days:
            return False
        if self.months is not None and day.month not in self.months:
            return False
        if AWAY[0] <= day <= AWAY[1] and (self.here or (chat.local and any(who == "D" for _, who, _ in self.lines))):
            return False
        return True


def conditions_of(text: str) -> dict:
    """What stands after the @ of a template's title."""
    found = {}
    for word in text.split():
        key, _, value = word.partition("=")
        if key in ("here", "often") and not value:
            found[key] = True
        elif key == "weight":
            found["weight"] = float(value)
        elif key in ("from", "until"):
            found["first" if key == "from" else "last"] = datetime.date.fromisoformat(value)
        elif key == "days":
            found["days"] = frozenset(WEEKDAYS.index(d) for d in value.split(","))
        elif key == "months":
            found["months"] = frozenset(int(m) for m in value.split(","))
        elif key == "hours":
            first, _, last = value.partition("-")
            found["hours"] = (int(first), int(last))
        else:
            raise ValueError(f"not a condition: {word!r}")
    return found


def load_chatter(name: str = CHATTER) -> tuple:
    """(the pools of words, the templates of each chat) of the small-talk file."""
    with open(os.path.join(QUESTIONS, name), encoding="utf-8") as f:
        lines = f.read().split("\n")
    start = next(n for n, line in enumerate(lines) if line.startswith(("$", "==")))     # the note before it is indented
    pools, templates, thread, template = {}, {}, None, None
    for n, raw in enumerate(lines[start:], start + 1):
        line = raw.strip()
        try:
            if not line:
                continue
            if line.startswith("$"):
                pool, _, values = line[1:].partition("=")
                pools[pool.strip()] = [v.strip() for v in values.split("|")]
            elif line.startswith("=="):
                thread, template = line[2:].strip(), None
                templates[thread] = []
            elif line.startswith("#"):
                title, _, conditions = line[1:].partition("@")
                template = Template(title.strip(), **conditions_of(conditions))
                templates[thread].append(template)
            else:
                optional = line.startswith("? ")
                who, colon, text = line[2 if optional else 0:].partition(": ")
                if not colon or template is None:
                    raise ValueError("a line of an exchange is written `Speaker: text`, under a `# title`")
                template.lines.append((optional, who, text))
        except (ValueError, KeyError) as e:
            raise ValueError(f"{name}, line {n}: {e}") from e
    return pools, templates


SLOT = re.compile(r"\{([^{}]*)\}")


def fill(text: str, pools: dict, drawn: dict, rng: random.Random) -> str:
    """A line with its slots filled: {this|that} takes one, {pool} a word of the pool (the same one for the
    whole exchange), {pool2} another word of the same pool."""
    def one(match: re.Match) -> str:
        inner = match.group(1)
        if "|" in inner:
            return rng.choice(inner.split("|"))
        base = inner.rstrip("0123456789")
        if inner not in drawn:
            taken = {value for key, value in drawn.items() if key.rstrip("0123456789") == base}
            drawn[inner] = rng.choice([value for value in pools[base] if value not in taken])
        return drawn[inner]
    return SLOT.sub(one, text)


def exchange(template: Template, chat: Chat, pools: dict, rng: random.Random) -> list:
    """One use of a template: [(who, text)], with names for its speakers and words for its slots."""
    letters = sorted({who for _, who, _ in template.lines if who in ("A", "B", "C")})
    named = {who for _, who, _ in template.lines if who in chat.others}
    cast = dict(zip(letters, rng.sample([m for m in chat.others if m not in named], len(letters))))
    cast.update({"D": OWNER, "O": chat.others[0]})
    drawn, said = {}, []
    for optional, who, text in template.lines:
        if optional and rng.random() < 0.5:
            continue
        said.append((cast.get(who, who), fill(text, pools, drawn, rng)))
    return said


# ---------------------------------------------------------------------- the chats

LINE = re.compile(r"^\[([^\]]+)\] (.*)$")


def passage_lines(passage: dict, chat: Chat) -> list:
    """The lines of a chat passage with their times: [(when, line as written)]."""
    lines = []
    for line in passage["text"].split("\n"):
        m = LINE.match(line)
        if not m:
            raise ValueError(f"not a line of a chat: {line!r}")
        lines.append((datetime.datetime.strptime(m.group(1), chat.stamp), line))
    return lines


def how_many(rng: random.Random, rate: float) -> int:
    """How many exchanges a day gets: `rate` on average, with quiet days and busy ones."""
    r = rate * rng.choice((0, 0.5, 1, 1, 1, 1.5, 2))
    return int(r) + (rng.random() < r - int(r))


REST_DAYS = 5                # an exchange is not used again in a chat for this many days (2, if it is one said often)
SAME_LINE_DAYS = 30          # and its opening line does not come back, word for word, for this many (unless said often)


def small_talk(chat: Chat, templates: list, pools: dict, skip: set, seed: int, scale: float) -> list:
    """The small talk of one chat over the whole time: [(when, line)]. `skip` are days that get none.

    A chat does not say the same thing every day: an exchange rests for some days after it was used,
    and an opening line is not repeated word for word within a month, unless it is one of those
    that are said all the time (a greeting, the weekly call for who is coming)."""
    rng = random.Random(f"{seed}:{chat.thread}")
    lines, used, opened = [], {}, {}
    long_ago = FIRST_DAY - datetime.timedelta(days=365)
    day = FIRST_DAY
    while day <= LAST_DAY:
        today, day = day, day + datetime.timedelta(days=1)
        if today in skip or (chat.family and AWAY[0] <= today <= AWAY[1]):
            continue
        usable = [t for t in templates if t.fits(today, chat)]
        clock = None
        first_minute, last_minute = chat.hours[0] * 60 + 5, chat.hours[1] * 60 - 15
        for minute in sorted(rng.sample(range(first_minute, last_minute), how_many(rng, chat.rate * scale))):
            choice = [t for t in usable if t.at(minute // 60)
                      and (today - used.get(t.title, long_ago)).days > (2 if t.often else REST_DAYS)]
            said = None
            while choice and said is None:
                template = rng.choices(choice, weights=[t.weight for t in choice])[0]
                said = exchange(template, chat, pools, rng)
                if not template.often and (today - opened.get(said[0][1], long_ago)).days <= SAME_LINE_DAYS:
                    choice, said = [t for t in choice if t is not template], None
            if said is None:
                continue                                 # nothing new to say at this hour
            used[template.title], opened[said[0][1]] = today, today
            when = datetime.datetime.combine(today, datetime.time(minute // 60, minute % 60, rng.randrange(60)))
            if clock and when <= clock:
                when = clock + datetime.timedelta(minutes=rng.randint(4, 25))
            for who, text in said:
                lines.append((when, f"[{when.strftime(chat.stamp)}] {who}: {text}"))
                when += datetime.timedelta(seconds=rng.randint(14, 80))
            clock = when
            if clock.date() != today:                    # ran past midnight: the day is over
                break
    return [(when, line) for when, line in lines if when.date() <= LAST_DAY]


# ---------------------------------------------------------------------- the mailbox

def berlin(day: datetime.date) -> datetime.timezone:
    """Berlin's distance from UTC on that day: summer time runs from the last Sunday of March to that of October."""
    def last_sunday(month: int) -> datetime.date:
        last = datetime.date(day.year, month, 31)
        return last - datetime.timedelta(days=(last.weekday() + 1) % 7)
    summer = last_sunday(3) <= day < last_sunday(10)
    return datetime.timezone(datetime.timedelta(hours=2 if summer else 1))


def message(sender: str, to: str, subject: str, when: datetime.datetime, body: str) -> str:
    """One mail as a mailbox file holds it."""
    address = re.search(r"<([^>]+)>", sender).group(1)
    stamp = f"{WEEKDAYS[when.weekday()]} {MONTHS[when.month - 1]} {when.day:2d} {when:%H:%M:%S} {when.year}"
    sent = email.utils.format_datetime(when.replace(tzinfo=berlin(when.date())))
    text = "\n".join(">" + line if line.startswith("From ") else line for line in body.strip("\n").split("\n"))
    return f"From {address} {stamp}\nFrom: {sender}\nTo: {to}\nSubject: {subject}\nDate: {sent}\n\n{text}\n"


MAIL_HEADS = (("From: ", "Von: "), ("To: ", "An: "), ("Subject: ", "Betreff: "))


def passage_mail(name: str, passage: dict, seed: int) -> tuple:
    """(when, the mail) of a mail passage. Its three head lines may be in German, as a mail program shows them."""
    head, _, body = passage["text"].partition("\n\n")
    values = []
    for line, starts in zip(head.split("\n"), MAIL_HEADS):
        start = next((s for s in starts if line.startswith(s)), None)
        if start is None:
            raise ValueError(f"{name}: a mail begins with From, To and Subject (or Von, An, Betreff), not {line!r}")
        values.append(line[len(start):])
    if len(values) != 3 or not body:
        raise ValueError(f"{name}: a mail is three head lines, an empty line, and its text")
    minute = random.Random(f"{seed}:mail:{name}").randrange(7 * 60, 19 * 60)
    when = datetime.datetime.combine(passage["date"], datetime.time(minute // 60, minute % 60))
    return when, message(values[0], values[1], values[2], when, body)


def euros(cents: int) -> str:
    return f"{cents // 100},{cents % 100:02d} €"


# The phone bills: the tariff every month, and what was added in some. In cents.
PHONE_EXTRAS = {
    (2024, 3): [("Gespräche ins Ausland", 249)],
    (2024, 7): [("Datenpaket 5 GB", 499)],
    (2024, 10): [("Datenpaket 5 GB", 499)],
    (2024, 12): [("Gespräche ins Ausland", 380)],
    (2025, 7): [("Roaming Türkei, 3 Tagespässe", 897)],
    (2025, 8): [("Roaming Türkei, 1 Tagespass", 299)],
}


def phone_bill(year: int, month: int) -> list:
    """The lines of one month's phone bill: [(what, cents)]. The tariff went up in March 2025."""
    return [("Tarif Allnet S", 1499 if (year, month) < (2025, 3) else 1699)] + PHONE_EXTRAS.get((year, month), [])


def phone_total(year: int) -> int:
    """What the phone bills of a year in the library come to, in cents."""
    return sum(cents for y, m in months_until(LAST_DAY, 25) if y == year for _, cents in phone_bill(y, m))


def months_until(last: datetime.date, day: int) -> list:
    """Every (year, month) from the first day of the library whose `day` is not after `last`."""
    found, year, month = [], FIRST_DAY.year, FIRST_DAY.month
    while datetime.date(year, month, day) <= last:
        found.append((year, month))
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return found


PARCEL_SENDERS = ("Buchhandlung Seitenweise", "Teeladen Morgenrot", "Sportversand Kante", "Elektro Funke",
                  "Schuhhaus Leisetreter", "Papeterie Bogen", "Fahrradteile Nord", "Kaffeerösterei Bohne")
CHECK_IN_ITEMS = (
    "Deniz: address form without the company field, by Friday",
    "Deniz: error states for card payments, in plain words",
    "Deniz: the basket on small screens",
    "Priya: second pass on the onboarding copy",
    "Priya: one tone for all the buttons",
    "Ingrid: decide on the illustration for the empty basket",
    "Ingrid: sign off the pricing page",
    "Tomás: book the lab for the next round of sessions",
    "Tomás: chase finance about the research invoices",
    "Devs: fix the login on staging",
    "Devs: the build has to run on a real phone before Thursday",
    "All: read the session notes before the review",
    "All: no new features until the flows are stable",
)
CHECK_INS = (datetime.date(2025, 2, 11), datetime.date(2025, 4, 22))        # the first and the last weekly check-in


def series_mails(seed: int, taken: set) -> list:
    """The mails that arrive by themselves: [(when, mail)]. `taken` are days that already have a parcel."""
    mails = []
    at = datetime.datetime.combine
    for year, month in months_until(LAST_DAY, 25):
        lines = phone_bill(year, month)
        body = (f"Guten Tag Herr Arman, Ihre Mobilfunkrechnung für {MONATE[month - 1]} {year} liegt in Ihrem Kundenkonto "
                "bereit.\n" + "\n".join(f"{what}: {euros(cents)}" for what, cents in lines)
                + f"\nRechnungsbetrag: {euros(sum(c for _, c in lines))}\n"
                "Der Betrag wird in den nächsten Tagen von Ihrem Konto abgebucht. Kundennummer 7 334 120.\n"
                "Ihr Funkwerk-Mobil-Team")
        mails.append((at(datetime.date(year, month, 25), datetime.time(6, 12)),
                      message("Funkwerk Mobil <rechnung@funkwerk-mobil.example>", OWNER,
                              f"Ihre Rechnung für {MONATE[month - 1]} {year}", at(datetime.date(year, month, 25),
                                                                                 datetime.time(6, 12)), body)))
    for year, month in months_until(LAST_DAY, 12):
        when = at(datetime.date(year, month, 12), datetime.time(3, 40))
        body = (f"Hallo Deniz, dein Abo Lichtspiel+ Standard läuft weiter. Für {MONATE[month - 1]} {year} haben wir "
                f"{euros(999 if year < 2025 else 1199)} abgebucht.\nDu kannst jederzeit zum Monatsende kündigen.\n"
                "Viel Spaß beim Schauen, dein Lichtspiel+ Team")
        mails.append((when, message("Lichtspiel+ <konto@lichtspiel-plus.example>", OWNER,
                                    f"Deine Rechnung für {MONATE[month - 1]} {year}", when, body)))

    rng = random.Random(f"{seed}:parcels")
    for year, month in months_until(LAST_DAY, 1):
        if rng.random() < 0.25:
            continue                                     # a month without a parcel
        day = datetime.date(year, month, rng.randint(2, 27))
        if day.weekday() == 6:
            day += datetime.timedelta(days=1)
        hour, minute = rng.randint(9, 17), rng.randrange(60)
        number = "00340 " + " ".join("".join(str(rng.randrange(10)) for _ in range(n)) for n in (4, 4, 4, 2))
        sender, kind = rng.choice(PARCEL_SENDERS), rng.choice(("handed", "handed", "handed", "station", "station", "box"))
        if day > LAST_DAY or day in taken or AWAY[0] <= day <= AWAY[1]:
            continue
        if kind == "station":
            subject = "Ihre Sendung ist abholbereit"
            body = (f"Guten Tag, Ihre Sendung {number} liegt seit heute {hour}:{minute:02d} Uhr in der Packstation 142 "
                    f"für Sie bereit. Bitte holen Sie sie innerhalb von sieben Tagen ab.\nAbsender: {sender}.\n"
                    "Ihr Gelbpost Kundenservice")
        else:
            subject = "Ihre Sendung wurde zugestellt"
            how = "zugestellt und persönlich übergeben" if kind == "handed" else "zugestellt: Einwurf in den Briefkasten"
            body = (f"Guten Tag, Ihre Sendung {number} wurde heute um {hour}:{minute:02d} Uhr {how}.\n"
                    f"Absender: {sender}. Bitte bewahren Sie diese Nachricht auf.\nIhr Gelbpost Kundenservice")
        when = at(day, datetime.time(hour, minute)) + datetime.timedelta(minutes=rng.randint(2, 9))
        mails.append((when, message("Gelbpost Kundenservice <service@gelbpost.example>", OWNER, subject, when, body)))

    rng = random.Random(f"{seed}:check-ins")
    day = CHECK_INS[0]
    while day <= CHECK_INS[1]:
        when = at(day, datetime.time(11, rng.randint(5, 40)))
        items = rng.sample(CHECK_IN_ITEMS, 3)
        body = ("Notes from this morning:\n" + "\n".join("- " + item for item in items)
                + "\nNext check-in: next Tuesday, 10:00, small room. Tomás")
        mails.append((when, message("Tomás Rivera <tomas@fennel-labs.example>", "Heron team",
                                    f"Heron check-in, {day.day} {MONTHS[day.month - 1]}: notes", when, body)))
        day += datetime.timedelta(days=7)
    return mails


# ---------------------------------------------------------------------- the calendar

@dataclasses.dataclass(frozen=True, order=True)
class Event:
    day: datetime.date
    start: str                      # "10:00", or "" for a whole day
    end: str                        # "10:30", or "" if the calendar gives no end
    summary: str


CALENDAR_LINE = re.compile(r"^(\w{3}) (\d{4}-\d\d-\d\d) (?:all day: (.+)|(\d\d:\d\d)(?:-(\d\d:\d\d))? (.+))$")
CLIMBING = "Klettern mit Maya, Boulderhalle Ostkreuz"
FOOTBALL = "Sonntagskicker, Sportplatz Lohmühle"
HAIRCUTS = ("2024-01-19", "2024-03-08", "2024-04-26", "2024-06-14", "2024-08-09", "2024-09-27", "2024-11-15",
            "2025-01-10", "2025-02-28", "2025-04-17", "2025-06-06", "2025-07-15", "2025-09-05", "2025-10-24")
HAIRCUT = "Friseur, Salon Kamm & Schere"
CLIMBING_2024 = ("2024-06-29", "2024-07-13", "2024-07-27", "2024-08-17", "2024-09-07", "2024-09-21", "2024-10-12",
                 "2024-11-02", "2024-11-23", "2024-12-14", "2025-01-11")
BIRTHDAYS = ((3, 14, "Lena's birthday"), (9, 14, "Annemin doğum günü"), (8, 22, "Paul Geburtstag"),
             (11, 5, "Maya's birthday"), (5, 3, "Babamın doğum günü"))
ONE_OFFS = (
    ("2024-02-03", "10:00", "11:00", "FitHaus Probetraining mit Bogdan"),
    ("2024-03-05", "08:30", "09:15", "Zahnärztin Dr. Demir, Kontrolle"),
    ("2024-03-16", "20:00", "22:00", "Abendessen mit Maya, Lokanta Mavi"),
    ("2024-06-15", "14:00", "16:00", "Bouldern mit Maya, Boulderhalle Ostkreuz"),
    ("2024-12-10", "08:00", "12:00", "Heizkostenableser (Hausverwaltung)"),
    ("2025-03-06", "19:30", "22:00", "Team dinner, Trattoria Sole"),
    ("2025-03-27", "18:00", "20:00", "Priya leaving drinks"),
    ("2025-04-28", "", "", "Heron launch"),
    ("2025-05-20", "14:00", "15:00", "Steuerbüro Brandt"),
    ("2025-06-06", "19:30", "22:30", "Saltwater Choir, Halle am Ufer"),
)
MOVED_GAME = datetime.date(2025, 3, 9)                 # the one Sunday the passages move to 10 o'clock


def passage_events(name: str, passage: dict) -> list:
    """The events a calendar passage lists, one to a line."""
    events = []
    for line in passage["text"].split("\n"):
        m = CALENDAR_LINE.match(line)
        if not m:
            raise ValueError(f"{name}: not a line of a calendar: {line!r}")
        day = datetime.date.fromisoformat(m.group(2))
        if WEEKDAYS[day.weekday()] != m.group(1):
            raise ValueError(f"{name}: {m.group(2)} is a {WEEKDAYS[day.weekday()]}, not a {m.group(1)}")
        events.append(Event(day, m.group(4) or "", m.group(5) or "", m.group(3) or m.group(6)))
    return events


def appointments() -> list:
    """The single appointments that no passage lists. They are set by hand, each to agree with a passage."""
    return [Event(datetime.date.fromisoformat(day), start, end, summary) for day, start, end, summary in ONE_OFFS]


def repeating_events(called_off: set) -> list:
    """What repeats in the calendar: football, the weekly check-in, climbing, the hairdresser, birthdays."""
    iso, week = datetime.date.fromisoformat, datetime.timedelta(days=7)
    events = []
    away = lambda day: AWAY[0] <= day <= AWAY[1]  # noqa: E731

    day = FIRST_DAY + datetime.timedelta(days=(6 - FIRST_DAY.weekday()) % 7)          # football, every Sunday
    while day <= LAST_DAY:
        if day == MOVED_GAME:
            events.append(Event(day, "10:00", "11:30", "Sonntagskicker (10 Uhr!), Sportplatz Lohmühle"))
        elif day not in called_off and not away(day):
            events.append(Event(day, "11:00", "12:30", FOOTBALL))
        day += week
    day = CHECK_INS[0]                                                                 # the weekly check-in
    while day <= CHECK_INS[1]:
        events.append(Event(day, "10:00", "10:30", "Heron weekly check-in"))
        day += week
    events += [Event(iso(day), "14:00", "16:00", CLIMBING) for day in CLIMBING_2024]
    events += [Event(datetime.date(2025, 2, d), "11:00", "13:00", CLIMBING) for d in (1, 8, 15, 22)]
    day = datetime.date(2025, 3, 5)                                                    # from March 2025 on Wednesdays
    while day <= datetime.date(2025, 8, 27):
        if not away(day):
            events.append(Event(day, "18:30", "20:00", CLIMBING))
        day += week
    events += [Event(iso(day), "14:00", "14:45", HAIRCUT) for day in HAIRCUTS]
    events += [Event(datetime.date(year, month, d), "", "", summary) for month, d, summary in BIRTHDAYS for year in (2024, 2025)]
    return events


def ics_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")


def calendar_file(events: list) -> str:
    """The events as one calendar file, in the order of their time."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Kalender//Export//DE", "CALSCALE:GREGORIAN", "X-WR-CALNAME:Deniz",
             "X-WR-TIMEZONE:Europe/Berlin"]
    for n, event in enumerate(sorted(set(events)), 1):
        day = f"{event.day:%Y%m%d}"
        lines += ["BEGIN:VEVENT", f"UID:{day}-{n:04d}@kalender.example", "DTSTAMP:20250919T180000Z"]
        if not event.start:
            lines += [f"DTSTART;VALUE=DATE:{day}", f"DTEND;VALUE=DATE:{event.day + datetime.timedelta(days=1):%Y%m%d}"]
        else:
            lines.append(f"DTSTART;TZID=Europe/Berlin:{day}T{event.start.replace(':', '')}00")
            if event.end:
                lines.append(f"DTEND;TZID=Europe/Berlin:{day}T{event.end.replace(':', '')}00")
        lines += [f"SUMMARY:{ics_text(event.summary)}", "END:VEVENT"]
    return "\n".join(lines + ["END:VCALENDAR"]) + "\n"


# ---------------------------------------------------------------------- the whole library

@dataclasses.dataclass
class Library:
    files: dict                     # path in the folder -> text
    placed: dict                    # passage name -> the file it is in
    generated: dict                 # path -> what in that file is not written by hand: small talk, series, what repeats
    seed: int
    scale: float

    @property
    def chars(self) -> int:
        return sum(len(text) for text in self.files.values())

    @property
    def digest(self) -> str:
        """A name for exactly this content: the same seed and scale give the same one."""
        h = hashlib.sha256()
        for path in sorted(self.files):
            h.update(path.encode() + b"\0" + self.files[path].encode() + b"\0")
        return h.hexdigest()[:16]


def problems(passages: dict | None = None) -> list:
    """What is wrong with the hand-written files, so that it is found before a library is built from them."""
    wrong = []
    try:
        passages = passages if passages is not None else load_passages()
        pools, templates = load_chatter()
    except (ValueError, KeyError, OSError) as e:
        return [str(e)]
    chats = {chat.thread: chat for chat in CHATS}
    for name, p in passages.items():
        try:
            if p["source"] == "WhatsApp":
                if p["thread"] not in chats:
                    wrong.append(f"{name}: no chat is called {p['thread']}")
                    continue
                for when, line in passage_lines(p, chats[p["thread"]]):
                    if when.date() != p["date"]:
                        wrong.append(f"{name}: a line is of {when.date()}, the passage of {p['date']}")
                    who = line.split("] ", 1)[1].split(": ", 1)[0]
                    if who != OWNER and who not in chats[p["thread"]].others:
                        wrong.append(f"{name}: {who} is not in the chat {p['thread']}")
            elif p["source"] == "Mail":
                passage_mail(name, p, SEED)
            elif p["source"] == "Calendar":
                passage_events(name, p)
            elif p["source"] != "Notes":
                wrong.append(f"{name}: a passage is from WhatsApp, Mail, Notes or Calendar, not {p['source']}")
            if p["quiet"] and p["source"] != "WhatsApp":
                wrong.append(f"{name}: only a chat can be kept quiet")
        except ValueError as e:
            wrong.append(f"{name}: {e}" if name not in str(e) else str(e))
    for thread, mine in templates.items():
        chat = chats.get(thread)
        if chat is None:
            wrong.append(f"{CHATTER}: no chat is called {thread}")
            continue
        speakers = {"D", "O"} if len(chat.others) == 1 else {"D", "A", "B", "C", *chat.others}
        for t in mine:
            where = f"{CHATTER}, {thread}, \"{t.title}\""
            if not t.lines or all(optional for optional, _, _ in t.lines):
                wrong.append(f"{where}: an exchange needs a line that is always there")
            for _, who, text in t.lines:
                if who not in speakers:
                    wrong.append(f"{where}: {who} does not speak in this chat")
                for inner in SLOT.findall(text):
                    if "|" not in inner and inner.rstrip("0123456789") not in pools:
                        wrong.append(f"{where}: there is no pool {inner}")
            if "{" in SLOT.sub("", "".join(text for _, _, text in t.lines)):
                wrong.append(f"{where}: a slot inside a slot")
            free = len(chat.others) - len({who for _, who, _ in t.lines if who in chat.others})
            if len({who for _, who, _ in t.lines if who in ("A", "B", "C")}) > free:
                wrong.append(f"{where}: more speakers than the chat has members")
    for chat in CHATS:
        if not templates.get(chat.thread):
            wrong.append(f"{CHATTER}: no small talk for {chat.thread}")
    return wrong


def build(scale: float = 1.0, seed: int = SEED) -> Library:
    """The library. `scale` is how much small talk it gets: 1 is the size the test is made for, 0 is none."""
    wrong = problems()
    if wrong:
        raise ValueError("the library cannot be built: " + "; ".join(wrong[:5]))
    passages = load_passages()
    pools, templates = load_chatter()
    files, placed, generated = {}, {}, {}

    for chat in CHATS:
        mine = {name: p for name, p in passages.items() if p["source"] == "WhatsApp" and p["thread"] == chat.thread}
        written, skip = [], set()
        for name, p in mine.items():
            written += passage_lines(p, chat)
            skip |= {p["date"]} | p["quiet"]
            placed[name] = chat.file
        talk = small_talk(chat, templates[chat.thread], pools, skip, seed, scale) if scale > 0 else []
        generated[chat.file] = "\n".join(line for _, line in talk)
        opening = datetime.datetime.combine(FIRST_DAY, datetime.time(chat.hours[0], 0))
        lines = [(opening, f"[{opening.strftime(chat.stamp)}] {chat.opening}")] + written + talk
        files[chat.file] = "\n".join(line for _, line in sorted(lines, key=lambda x: x[0])) + "\n"

    mails = []
    for name, p in passages.items():
        if p["source"] == "Mail":
            mails.append(passage_mail(name, p, seed))
            placed[name] = MAILBOX
    parcel_days = {p["date"] for p in passages.values() if p["source"] == "Mail" and "Gelbpost" in p["people"]}
    series = series_mails(seed, parcel_days)
    generated[MAILBOX] = "\n".join(mail for _, mail in series)
    files[MAILBOX] = "\n".join(mail for _, mail in sorted(mails + series, key=lambda x: x[0]))

    for name, p in passages.items():
        if p["source"] == "Notes":
            files[NOTES + p["thread"]] = p["text"] + "\n"
            placed[name] = NOTES + p["thread"]

    listed = []
    for name, p in passages.items():
        if p["source"] == "Calendar":
            listed += passage_events(name, p)
            placed[name] = CALENDAR
    called_off = {max(p["quiet"]) for name, p in passages.items() if name.startswith("kick-off-")}
    repeating = [e for e in repeating_events(called_off) if e not in listed]
    generated[CALENDAR] = "\n".join(e.summary for e in repeating)
    files[CALENDAR] = calendar_file(listed + appointments() + repeating)
    return Library(files, placed, generated, seed, scale)


def write(library: Library, folder: str) -> None:
    """Write the library's files under `folder`."""
    for path, text in library.files.items():
        full = os.path.join(folder, *path.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


def described(library: Library) -> str:
    lines = [f"{'file':42s} {'characters':>10s} {'lines':>7s}"]
    for path in sorted(library.files):
        text = library.files[path]
        lines.append(f"{path:42s} {len(text):10,d} {text.count(chr(10)):7,d}")
    by_hand = len(load_passages())
    lines.append(f"{len(library.files)} files, {library.chars:,} characters; {by_hand} passages written by hand, the rest "
                 f"small talk and series (seed {library.seed}, scale {library.scale:g}); digest {library.digest}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="write the library here (it is only described if this is left out)")
    ap.add_argument("--scale", type=float, default=1.0, help="how much small talk: 1 is the test's size, 0 is none")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    wrong = problems()
    for line in wrong:
        print("not right:", line)
    if wrong:
        return 1
    library = build(args.scale, args.seed)
    print(described(library))
    if args.folder:
        if os.path.exists(args.folder) and os.listdir(args.folder):
            print(f"{args.folder} is not empty; name a folder that is new or empty")
            return 1
        write(library, args.folder)
        print("written to", args.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
