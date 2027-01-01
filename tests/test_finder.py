"""Tests for the loop's search (bonsai/finder.py): how a text is cut into passages, how a search ranks
them by words and by meaning, what is kept on disk, and a whole `bonsai ask --search`. No model is
needed: the embedding model is a stand-in that knows a few ideas, the model that writes is the
stand-in server of test_ask, and the box is a local process."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_ask  # noqa: E402
from bonsai import ask, finder, rlm  # noqa: E402
from bonsai.client import ServerError  # noqa: E402
from bonsai.server import ServerStartError  # noqa: E402


class Ideas:
    """Stands in for the embedding model: a text's vector says which of a few ideas its words belong to,
    whatever the language. Counts what it was asked, and can be made to fail."""

    IDEAS = (("physiotherapy", "physio", "fizik", "tedavi", "tedaviye"), ("mom", "mother", "anne", "annem"),
             ("parcel", "paket", "sendung"), ("neighbour", "nachbarn", "nachbar"), ("farewell", "goodbye", "abschied"),
             ("bring", "take", "mitbringen"))

    def __init__(self, name="stand-in:1"):
        self.name = name
        self.asked: list[list[str]] = []
        self.started = self.stopped = 0
        self.broken = False

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def embed(self, texts):
        if self.broken:
            raise ServerError("the embedding model has gone away")
        self.asked.append(list(texts))
        vectors = []
        for text in texts:
            words = set(finder.words_of(text))
            v = [1.0 if words & set(idea) else 0.0 for idea in self.IDEAS] + [0.05]
            size = math.sqrt(sum(x * x for x in v))
            vectors.append([x / size for x in v])
        return vectors


def chat(day, *lines):
    return "\n".join(f"[{day} 09:{n:02d}:00] {line}" for n, line in enumerate(lines))


class Cutting(unittest.TestCase):
    def cut(self, text, **kw):
        found = finder.passages(text, **kw)
        for p in found:                                   # whole lines, each time
            self.assertTrue(p.start == 0 or text[p.start - 1] == "\n", text[p.start - 20:p.start + 20])
            self.assertTrue(p.end == len(text) or text[p.end] == "\n")
            self.assertTrue(text[p.start:p.end].strip())
        self.assertTrue(all(a.end <= b.start for a, b in zip(found, found[1:])))        # in order, none inside another
        return [text[p.start:p.end] for p in found]

    def test_a_short_text_is_one_passage_and_an_empty_one_is_none(self):
        self.assertEqual(self.cut("one line\nand another"), ["one line\nand another"])
        self.assertEqual(self.cut(""), [])
        self.assertEqual(self.cut("\n\n  \n"), [])

    def test_a_day_of_a_chat_that_says_something_stands_by_itself(self):
        small = [chat(f"0{d}.06.2025", "Anne: günaydın oğlum", "Deniz: günaydın anne") for d in range(1, 4)]
        knee = chat("04.06.2025", "Anne: bugün ortopediye gittim, Dr. Selim Bey baktı",
                    "Anne: sağ dizde kireçlenme varmış, ameliyat gerekmiyor şimdilik",
                    "Anne: haftada iki gün fizik tedavi yazdı, salı ve perşembe", "Deniz: ilaç verdi mi?",
                    "Anne: bir krem, bir de ağrı olursa hap. Merdiven çıkma dedi", "Deniz: Elif götürsün seni fizik tedaviye",
                    "Anne: baban götürüyor, merak etme")
        after = [chat(f"0{d}.06.2025", "Anne: yemek yedin mi", "Deniz: yedim anne") for d in range(5, 9)]
        cut = self.cut("\n".join(small + [knee] + after))
        self.assertIn(knee, cut)                          # the day about the knee, whole and alone
        self.assertEqual(cut[0], "\n".join(small))        # the short days before it share a passage, and so do those after
        self.assertEqual(cut[-1], "\n".join(after))

    def test_a_passage_is_not_ended_for_a_new_day_with_next_to_nothing_in_it(self):
        one = chat("03.06.2025", "Anne: resim nasıl gönderiliyor")
        long_day = chat("04.06.2025", *[f"Anne: {'uzun bir mesaj ' * 4}{n}" for n in range(8)])
        cut = self.cut(one + "\n" + long_day)
        self.assertEqual(cut, [one + "\n" + long_day])    # 600 characters: under the limit, so the lone line stays with it

    def test_a_day_longer_than_a_passage_is_cut_between_lines(self):
        day = chat("04.06.2025", *[f"Lena: {'noch eine Nachricht ' * 3}{n}" for n in range(30)])
        cut = self.cut(day)
        self.assertGreater(len(cut), 2)
        self.assertTrue(all(len(c) <= finder.MAX_CHARS for c in cut))
        self.assertEqual("\n".join(cut), day)             # nothing lost and nothing twice

    def test_a_new_mail_always_begins_a_passage_and_a_mail_stays_whole(self):
        def mail(who, subject, body):
            return (f"From {who} Thu Feb 27 12:48:00 2025\nFrom: {who}\nTo: Deniz Arman\nSubject: {subject}\n"
                    f"Date: Thu, 27 Feb 2025 12:48:00 +0100\n\n{body}")

        first = mail("service@gelbpost.example", "Ihre Sendung wurde zugestellt",
                     "Guten Tag, Ihre Sendung wurde heute zugestellt.\n" + "Bitte bewahren Sie diese Nachricht auf. " * 9)
        second = mail("konto@lichtspiel.example", "Deine Rechnung", "Hallo Deniz, 9,99 €.")
        self.assertGreater(len(first), finder.TARGET_CHARS)                  # longer than days of a chat may share
        self.assertEqual(self.cut(first + "\n\n" + second + "\n"), [first, second])

    def test_a_long_note_is_cut_at_an_empty_line_before_anywhere_else(self):
        paragraphs = [f"Paragraph {n}. " + "It goes on for a while and says little. " * 8 for n in range(4)]
        cut = self.cut("\n\n".join(paragraphs))
        self.assertEqual(cut, ["\n\n".join(paragraphs[:2]), "\n\n".join(paragraphs[2:])])

    def test_a_line_longer_than_a_passage_is_cut_into_pieces(self):
        line = "x" * (2 * finder.MAX_CHARS + 10)
        found = finder.passages("before\n" + line + "\nafter")
        self.assertEqual([p.end - p.start for p in found], [6, finder.MAX_CHARS, finder.MAX_CHARS, 10, 5])

    def test_entries_of_a_calendar_are_kept_whole(self):
        def entry(n):
            return (f"BEGIN:VEVENT\nUID:2025010{n}-000{n}@kalender.example\nDTSTAMP:20250919T180000Z\n"
                    f"DTSTART;TZID=Europe/Berlin:2025010{n}T140000\nDTEND;TZID=Europe/Berlin:2025010{n}T144500\n"
                    f"SUMMARY:Friseur\\, Salon Kamm & Schere {n}\nEND:VEVENT")

        cut = self.cut("BEGIN:VCALENDAR\nVERSION:2.0\n" + "\n".join(entry(n) for n in range(1, 8)) + "\nEND:VCALENDAR")
        for n in range(1, 8):
            self.assertEqual(sum(entry(n) in c for c in cut), 1, n)
        self.assertGreater(len(cut), 2)

    def test_in_a_folders_text_a_passage_knows_its_file_and_never_reaches_into_the_next(self):
        files = {"Notes/wifi.md": "# Wifi\n\nPassword: kirschbaum-41", "Notes/bike.md": "# Bike\n\nFrame number: WBK48213Z",
                 "empty.txt": ""}
        text = ask.as_one_text(files)
        found = finder.passages(text, folder=True)
        self.assertEqual([(p.file, text[p.start:p.end]) for p in found],
                         [("Notes/wifi.md", files["Notes/wifi.md"]), ("Notes/bike.md", files["Notes/bike.md"])])
        # a single file is not a folder: a line that looks like a file's heading is a line like any other
        self.assertEqual([p.file for p in finder.passages(text)], [""])

    def test_no_passage_of_a_mixed_text_is_longer_than_the_limit(self):
        text = "\n".join([chat("01.02.2025", *["Paul: " + "wer hat die Milch " * n for n in range(1, 12)]),
                          "", "A paragraph. " * 90, "", "word " * 400, "", "y" * 3000, "last line"])
        cut = [text[p.start:p.end] for p in finder.passages(text)]      # lines longer than a passage are in it: cut inside
        self.assertTrue(all(len(c) <= finder.MAX_CHARS for c in cut))
        self.assertEqual(sum(len(c.replace("\n", "")) for c in cut), len(text.replace("\n", "")))


class ByWords(unittest.TestCase):
    TEXTS = ["Tomás brought the report on Tuesday", "the trip to İzmir is in July, the flight leaves early",
             "the the the and and of to a report", "Elif götürsün seni fizik tedaviye", "bugün fizik tedavi vardı, yoruldum",
             "Bergmannstraße 41, the flat", "the report of the committee on the report"]

    def setUp(self):
        self.words = finder.Words(self.TEXTS)

    def best(self, query):
        ranked = self.words.ranked(query)
        return self.TEXTS[ranked[0][0]] if ranked else None

    def test_accents_and_capitals_do_not_matter(self):
        self.assertEqual(self.best("tomas"), self.TEXTS[0])
        self.assertEqual(self.best("IZMIR"), self.TEXTS[1])
        self.assertEqual(self.best("bergmannstrasse"), self.TEXTS[5])
        self.assertEqual(finder.words_of("Çok ŞÜKÜR, İyi_misin? 9,99 €"), ["cok", "sukur", "iyi", "misin", "9", "99"])

    def test_the_rarer_word_counts_for_more(self):
        self.assertEqual(self.best("the flight"), self.TEXTS[1])                 # "the" is everywhere, "flight" in one place
        self.assertIsNone(self.best("nothing of this"[:7]))                     # no passage holds the word: nothing comes back
        self.assertEqual(self.words.ranked(""), [])

    def test_a_longer_form_of_a_word_counts_but_for_less_than_the_word(self):
        ranked = [self.TEXTS[i] for i, _ in self.words.ranked("tedavi")]
        self.assertEqual(ranked, [self.TEXTS[4], self.TEXTS[3]])                 # "tedavi" before "tedaviye"
        self.assertEqual(self.words.longer_forms("tedavi"), ["tedaviye"])
        self.assertEqual(self.words.longer_forms("the"), [])                     # too short a word to stand for longer ones

    def test_saying_a_word_often_helps_less_and_less(self):
        scores = dict(self.words.ranked("report"))
        self.assertGreater(scores[6], scores[0])                                 # twice in one passage beats once ...
        self.assertLess(scores[6], 2 * scores[0])                                # ... but not twice over

    def test_a_score_is_the_share_of_the_querys_words_a_passage_holds(self):
        (_, whole), = self.words.ranked("izmir flight july")                     # every word of it, each said once
        self.assertGreater(whole, 0.6)
        self.assertLess(whole, 0.8)
        (_, half), = self.words.ranked("izmir zeppelin")                         # one word of two, the other is nowhere
        self.assertLess(half, 0.5)
        self.assertTrue(all(0.0 < score < 1.0 for _, score in self.words.ranked("the report on the flight")))
        self.assertLess(dict(self.words.ranked("report " * 3))[6], 1.0)          # however often a word is said
        common = dict(self.words.ranked("the physiotherapy"))                    # only the common word is there: little
        self.assertLess(max(common.values()), 0.25)


class ByMeaning(unittest.TestCase):
    KNEE = chat("04.06.2025", "Anne: haftada iki gün fizik tedavi yazdı, salı ve perşembe",
                "Deniz: Elif götürsün seni fizik tedaviye", "Anne: baban götürüyor, merak etme",
                *["Anne: " + "merdiven çıkma dedi doktor " * 3] * 4)
    TEXT = "\n".join([chat("01.06.2025", *["Maya: who takes the bins out, who takes the bottles, who takes it all"] * 6),
                      KNEE,
                      chat("09.06.2025", *["Paul: her bike, her keys, her everything is in the hallway to take"] * 6)])

    def test_a_question_in_another_language_finds_the_passage_that_words_do_not(self):
        asked = "Who takes mom to her physiotherapy?"
        found = finder.Finder(self.TEXT)
        self.assertNotIn("baban götürüyor", found.search(asked, 1)[0])           # by words: whoever says "who takes" most
        self.assertEqual(found.log[-1]["by"], "words")
        ideas = Ideas()
        found.learn(ideas)
        self.assertIn("baban götürüyor", found.search(asked, 1)[0])
        self.assertEqual(found.log[-1]["by"], "meaning and words")
        self.assertTrue(ideas.asked[-1][0].startswith("Instruct: "))            # a query is asked in the model's own form ...
        self.assertTrue(ideas.asked[-1][0].endswith("Query:" + asked))
        self.assertFalse(any(t.startswith("Instruct") for batch in ideas.asked[:-1] for t in batch))   # ... a passage as it is

    def test_two_rankings_become_one(self):
        def order(by_meaning, by_words):
            return [i for i, _ in finder.together(by_meaning, by_words)]

        close = [(7, 0.71), (3, 0.64), (8, 0.41), (9, 0.30)]
        self.assertEqual(order(close, []), [7, 3, 8, 9])                         # no word of the query anywhere: by meaning
        # 9 holds nearly all the query's rare words, a code say: first, whatever the model made of it. 8 shares a
        # common word with the query: that moves nothing
        self.assertEqual(order(close, [(9, 0.95), (8, 0.2)]), [9, 7, 3, 8])
        self.assertEqual(order(close, [(3, 0.5)]), [3, 7, 8, 9])                 # half the words settle a near thing
        scores = dict(finder.together(close, [(9, 0.95), (8, 0.2)]))
        self.assertAlmostEqual(scores[9], 0.30 + finder.WORDS_WEIGHT * 0.95 ** 2)
        self.assertAlmostEqual(scores[8], 0.41 + finder.WORDS_WEIGHT * 0.04)
        self.assertEqual(order([(2, 0.5), (1, 0.5)], []), [1, 2])               # nothing to tell them apart: as they stand
        self.assertEqual(finder.together([], []), [])

    def test_if_the_model_goes_away_the_words_still_answer(self):
        found, ideas = finder.Finder(self.TEXT), Ideas()
        found.learn(ideas)
        ideas.broken = True
        self.assertIn("fizik tedavi", found.search("fizik tedavi", 1)[0])
        self.assertEqual(found.log[-1]["by"], "words")

    def test_the_text_is_handed_to_the_model_a_few_passages_at_a_time_with_a_rest_after_each(self):
        text = "\n\n".join(f"Paragraph {n}. " + "Something is said here at some length. " * 18 for n in range(40))
        found, ideas, rests, said = finder.Finder(text), Ideas(), [], []
        made = found.learn(ideas, pause=rests.append, progress=lambda done, of: said.append((done, of)))
        self.assertEqual(len(found.passages), 40)
        self.assertEqual([len(batch) for batch in ideas.asked], [finder.BATCH, finder.BATCH, 8])
        self.assertEqual((len(rests), said), (3, [(16, 40), (32, 40), (40, 40)]))
        self.assertEqual((made["passages"], made["kept"]), (40, False))
        self.assertEqual(found.meaning.count, 40)


class Kept(unittest.TestCase):
    TEXT = "\n\n".join(f"Paragraph {n}: the walnut password is in here somewhere. " + "More words follow. " * 30
                       for n in range(6))

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cache = Path(self.folder.name) / "finder"

    def learn(self, text, embedder, folder=False):
        found = finder.Finder(text, folder=folder)
        return found, found.learn(embedder, self.cache)

    def test_a_text_is_read_by_the_model_once(self):
        ideas = Ideas()
        first, made = self.learn(self.TEXT, ideas)
        self.assertFalse(made["kept"])
        asked = len(ideas.asked)
        again, made = self.learn(self.TEXT, ideas)
        self.assertTrue(made["kept"])
        self.assertEqual(len(ideas.asked), asked)                                # nothing was read again
        self.assertEqual(list(again.meaning.values), list(first.meaning.values))
        self.assertEqual(again.search("walnut", 2), first.search("walnut", 2))

    def test_another_text_another_model_or_another_way_of_reading_it_is_read_anew(self):
        ideas = Ideas()
        self.learn(self.TEXT, ideas)
        for text, embedder, folder in ((self.TEXT + "\n\nOne more paragraph.", ideas, False), (self.TEXT, Ideas("other:2"), False),
                                       (self.TEXT, ideas, True)):
            self.assertFalse(self.learn(text, embedder, folder)[1]["kept"])
        self.assertEqual(len(list(self.cache.glob("*.index"))), 4)

    def test_the_kept_index_does_not_hold_the_text(self):
        self.learn(self.TEXT, Ideas())
        (kept,) = self.cache.glob("*.index")
        data = kept.read_bytes()
        for word in (b"walnut", b"password", b"Paragraph"):
            self.assertNotIn(word, data)
        self.assertIn(b'"dims": 7', data.split(b"\n", 1)[0])                     # what it is, then numbers only

    def test_an_index_that_is_damaged_or_of_another_size_is_made_again(self):
        ideas = Ideas()
        self.learn(self.TEXT, ideas)
        (kept,) = self.cache.glob("*.index")
        kept.write_bytes(kept.read_bytes()[:-9])
        self.assertFalse(self.learn(self.TEXT, ideas)[1]["kept"])
        kept.write_bytes(b"not an index")
        self.assertFalse(self.learn(self.TEXT, ideas)[1]["kept"])
        self.assertTrue(self.learn(self.TEXT, ideas)[1]["kept"])

    def test_only_the_newest_indexes_are_kept(self):
        ideas = Ideas()
        for n in range(finder.KEPT + 3):
            found, _ = self.learn(f"{self.TEXT}\n\nVersion {n}.", ideas)
            os.utime(self.cache / f"{finder.index_key(found.text, False, ideas.name)}.index", (1000 + n, 1000 + n))
        left = list(self.cache.glob("*.index"))
        self.assertEqual(len(left), finder.KEPT)
        self.assertTrue(self.learn(f"{self.TEXT}\n\nVersion {finder.KEPT + 2}.", ideas)[1]["kept"])    # the newest is there
        self.assertFalse(self.learn(f"{self.TEXT}\n\nVersion 0.", ideas)[1]["kept"])                   # the oldest went


class TheFunction(unittest.TestCase):
    FILES = {"Notes/home/wifi.md": "# Wifi (home)\n\nNetwork: Bergmann-4B\nPassword: kirschbaum-41",
             "WhatsApp/WG.txt": chat("03.02.25", "Lena: Der neue Router ist da", "Lena: Passwort: walnuss-88-tee"),
             "Notes/home/bike.md": "# Bike\n\nFrame number: WBK48213Z"}

    def setUp(self):
        self.text = ask.as_one_text(self.FILES)
        self.found = finder.Finder(self.text, folder=True)

    def test_what_comes_back_names_the_file_and_the_place_and_the_place_is_right(self):
        (hit,) = self.found.search("frame number", 1)
        head, _, body = hit.partition("\n")
        self.assertEqual(body, self.FILES["Notes/home/bike.md"])
        start = self.text.index("# Bike")
        self.assertEqual(head, f"[Notes/home/bike.md, context[{start}:{start + len(body)}]]")
        self.assertEqual(eval(head[1:-1].split(", ", 1)[1], {"context": self.text}), body)     # the place, as code would read it
        # a single file has no name to give
        alone = finder.Finder(self.FILES["Notes/home/bike.md"])
        self.assertEqual(alone.search("frame", 1), [f"[context[0:{len(body)}]]\n{body}"])

    def test_a_file_is_found_by_its_name_too(self):
        self.assertIn("kirschbaum-41", self.found.search("wifi", 1)[0])
        self.assertIn("walnuss-88-tee", self.found.search("whatsapp wg", 1)[0])

    def test_k_is_kept_within_bounds_and_values_that_are_not_a_search_are_refused(self):
        self.assertEqual(len(self.found.search("passwort password", 20)), 2)     # no more than hold a word of it
        self.assertEqual(len(self.found.search("passwort password", 0)), 1)
        self.assertEqual(len(self.found.search("passwort password")), 2)
        self.assertEqual(len(self.found.search("passwort password", 1.0)), 1)    # a whole number, however it is written
        for wrong in ((None,), ("",), ("  ",), (["a"],), ("x", "3"), ("x", 2.5), ("x", True)):
            with self.assertRaises(ValueError, msg=wrong):
                self.found.search(*wrong)
        many = finder.Finder("\n\n".join(f"{'needle ' * 60}{n}" for n in range(40)))
        self.assertEqual(len(many.search("needle", 1000)), finder.MAX_K)

    def test_every_search_of_a_run_is_noted(self):
        self.found.search("frame number", 1)
        self.found.search("router")
        self.assertEqual([(s["query"], s["k"], s["by"], len(s["found"])) for s in self.found.log],
                         [("frame number", 1, "words", 1), ("router", 5, "words", 1)])
        start, end = self.found.log[0]["found"][0]
        self.assertEqual(self.text[start:end], self.FILES["Notes/home/bike.md"])

    def test_the_line_for_the_system_prompt_says_how_the_search_goes(self):
        tools = self.found.tools()
        rlm.check_tools(tools)                                                   # a name and a function the loop takes
        self.assertEqual(list(tools), ["search"])
        self.assertIn("found by the words in it.", tools["search"]["description"])
        self.assertIn("- `search`: search(query: str, k: int = 5) -> list[str]: the k passages of `context`",
                      rlm.system_prompt(tools))
        self.found.learn(Ideas())
        self.assertIn("found by meaning as well as by words", self.found.tools()["search"]["description"])
        self.assertEqual(self.found.tools()["search"]["tool"]("frame number", 1), self.found.search("frame number", 1))


class TheServer(unittest.TestCase):
    def test_the_embedding_model_gets_a_small_server_of_its_own(self):
        from bonsai import config
        with tempfile.TemporaryDirectory() as home:
            model = os.path.join(home, "embed.gguf")
            with open(model, "w") as f:
                f.write("12345")
            cfg = config.defaults()
            cfg["model"]["embedding"] = model
            self.assertEqual(finder.embedding_file(cfg), model)
            server = finder.EmbedServer(cfg)
            self.assertEqual(server.name, "embed.gguf:5")                        # a changed file is another model
            own = server.server.cfg
            self.assertEqual((own["model"]["path"], own["server"]["port"], own["server"]["context"], own["server"]["drafting"]),
                             (model, cfg["ask"]["search_port"], 2048, "none"))
            self.assertEqual(own["server"]["extra_args"][:3], ["--embedding", "--pooling", "last"])
            self.assertEqual(cfg["server"]["drafting"], "draft-mtp")              # the settings it was made from are untouched
            cfg["model"]["embedding"] = os.path.join(home, "missing.gguf")
            self.assertIsNone(finder.embedding_file(cfg))
            self.assertIsNone(ask.embedder_for(cfg))

    def test_a_text_the_server_will_not_take_whole_is_cut_shorter_until_it_does(self):
        server = finder.EmbedServer.__new__(finder.EmbedServer)

        class Client:
            asked = []

            def embeddings(self, texts):
                Client.asked.append([len(t) for t in texts])
                if len(texts) > 1 or len(texts[0]) > 300:
                    raise ServerError("input is too large")
                return [[float(len(t))] for t in texts]

        server.server = type("S", (), {"client": Client()})()
        self.assertEqual(server.embed(["a" * 100, "b" * 1000]), [[100.0], [250.0]])
        self.assertEqual(Client.asked, [[100, 1000], [100], [1000], [500], [250]])
        with self.assertRaises(ServerError):
            server.server.client.embeddings = lambda texts: (_ for _ in ()).throw(ServerError("down"))
            server.embed(["short"])


class WholeRun(test_ask.LocalBoxCase):
    """`bonsai ask --search` from the command line down to the model's code calling search() in a box session."""

    SEARCH = "I search first.\n\n```repl\nfor p in search('gamma delta', 2):\n    print(p)\n```"
    ANSWER = "Done.\n\n```repl\nanswer['content'] = 'three'\nanswer['ready'] = True\n```"

    def setUp(self):
        super().setUp()
        self.ideas = None                    # the embedding model a run finds installed: none, unless a test puts one here
        self.addCleanup(setattr, ask, "embedder_for", ask.embedder_for)
        ask.embedder_for = lambda cfg: self.ideas
        with open(self.doc, "w") as f:
            f.write("\n\n".join(["alpha beta. " * 40, "gamma delta, and the answer is three. " * 12, "epsilon. " * 60]))

    def run_search(self, *argv):
        test_ask.StandInModel.replies = {"root": [self.SEARCH, self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "What is the answer?", *argv)
        self.assertEqual(code, 0, shown)
        return shown, self.record()

    def test_a_run_with_search_lists_the_function_and_the_models_code_can_call_it(self):
        shown, record = self.run_search("--search")
        self.assertIn("Search: 3 passages, found by their words. (No embedding model at", shown)
        self.assertIn("the code called search()", shown)
        self.assertIn("2 turns, 2 blocks run in the box, 0 sub-calls, 1 searches", shown)
        system = record["history"][0]["content"]
        self.assertEqual(system, rlm.system_prompt(finder.Finder("x").tools()))
        self.assertIn("\n6. Custom tools and data available in the REPL:\n- `search`: search(query: str, k: int = 5)", system)
        came_back = record["history"][4]["content"]                              # what the model's block printed
        self.assertTrue(came_back.startswith("REPL output:\n\n[context["), came_back[:80])
        self.assertIn("gamma delta, and the answer is three.", came_back)
        self.assertNotIn("epsilon", came_back)                                   # the passage, not the text around it
        search = record["search"]
        self.assertEqual((search["passages"], search["by"], search["embedder"], search["index"]), (3, "words", None, None))
        self.assertEqual([(s["query"], s["k"], len(s["found"])) for s in search["searches"]], [("gamma delta", 2, 1)])
        self.assertEqual(record["answer"], "three")

    def test_a_search_whose_result_is_not_printed_is_answered_with_a_note(self):
        bare = "I search first.\n\n```repl\nsearch('gamma delta', 2)\n```"
        test_ask.StandInModel.replies = {"root": [bare, self.SEARCH, self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "What is the answer?", "--search")
        self.assertEqual(code, 0, shown)
        record = self.record()
        told = record["history"][4]["content"]
        self.assertTrue(told.startswith("REPL output:\n\nNote: `search(...)` stood on a line by itself, so what it returned "
                                        "was discarded and is not shown. Print it, for instance `for p in search(\"...\"): "
                                        "print(p)`."), told)
        self.assertNotIn("gamma delta", told)                                    # the passages were found and went nowhere
        self.assertEqual([s["query"] for s in record["search"]["searches"]], ["gamma delta", "gamma delta"])
        self.assertIn("gamma delta, and the answer is three.", record["history"][7]["content"])
        self.assertEqual(finder.Finder("x").tools()["search"]["to_print"], 'for p in search("..."): print(p)')

    def test_without_the_flag_the_loop_is_the_one_every_earlier_number_is_from(self):
        test_ask.StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        code, shown = self.run_ask(self.doc, "What is the answer?")
        self.assertEqual(code, 0, shown)
        record = self.record()
        self.assertEqual(record["history"][0]["content"], rlm.SYSTEM_PROMPT)
        self.assertIsNone(record["search"])
        self.assertNotIn("Search:", shown)
        self.assertNotIn("searches", shown)
        # and the config can switch it on, and the flag off again
        with open(os.path.join(self.home.name, "config.toml"), "a") as f:
            f.write("search = true\n")
        shown, record = self.run_search()
        self.assertEqual(record["search"]["by"], "words")
        test_ask.StandInModel.replies = {"root": [self.ANSWER], "sub": []}
        self.assertEqual(self.run_ask(self.doc, "What is the answer?", "--no-search")[0], 0)
        self.assertIsNone(self.record()["search"])

    def test_with_an_embedding_model_the_text_is_read_once_and_then_found_by_meaning(self):
        self.ideas = Ideas()
        shown, record = self.run_search("--search", "--fast")
        self.assertIn("Search: 3 passages. Reading them with the embedding model, once for this text ...", shown)
        self.assertIn("and kept for the next run", shown)
        self.assertEqual((record["search"]["by"], record["search"]["embedder"]), ("meaning and words", "stand-in:1"))
        self.assertEqual((record["search"]["index"]["kept"], record["search"]["index"]["passages"]), (False, 3))
        self.assertEqual(record["search"]["searches"][0]["by"], "meaning and words")
        self.assertIn("found by meaning as well as by words", record["history"][0]["content"])
        self.assertEqual((self.ideas.started, self.ideas.stopped), (1, 1))       # its server is not left running
        self.assertTrue(os.listdir(os.path.join(self.home.name, "finder")))
        read = len(self.ideas.asked)

        shown, record = self.run_search("--search", "--fast")
        self.assertIn("taken from the index kept from an earlier run", shown)
        self.assertTrue(record["search"]["index"]["kept"])
        self.assertEqual(len(self.ideas.asked), read + 1)                        # the one search of this run, nothing more
        self.assertEqual((self.ideas.started, self.ideas.stopped), (2, 2))

    def test_an_embedding_model_that_does_not_start_leaves_the_search_to_the_words(self):
        self.ideas = Ideas()
        self.ideas.start = lambda: (_ for _ in ()).throw(ServerStartError("llama-server exited while starting"))
        shown, record = self.run_search("--search", "--fast")
        self.assertIn("The embedding model could not be used (llama-server exited while starting); the search goes by "
                      "words only.", shown)
        self.assertEqual((record["search"]["by"], record["search"]["embedder"]), ("words", None))
        self.assertIn("failed", record["search"]["index"])
        self.assertIn("found by the words in it.", record["history"][0]["content"])
        self.assertEqual(self.ideas.stopped, 1)
        self.assertEqual(record["answer"], "three")


if __name__ == "__main__":
    unittest.main()
