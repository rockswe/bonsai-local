"""The assistant's places: General and projects, what is attached to them, and what a question in each reads."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bonsai import ask, projects  # noqa: E402
from bonsai.projects import GENERAL, Projects, Refused  # noqa: E402


class Places(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name).resolve()
        self.places = Projects(projects.path_of(self.root / "home"))
        self.addCleanup(self.places.close)
        for name, text in (("notes/lease.md", "The lease runs until March.\n"), ("notes/wifi.md", "walnuss-88-tee\n"),
                           ("notes/.hidden", "x"), ("tax/2024.txt", "Refund: 212.40\n"), ("trip/plan.md", "Fly on Friday.\n"),
                           ("other/notes/todo.md", "Water the plants.\n"), ("letter.txt", "Dear Deniz,\n")):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)

    def path(self, name):
        return str(self.root / name)

    def test_a_project_is_made_renamed_and_deleted(self):
        tax = self.places.create("  Tax   2024 ")
        self.assertEqual([(p["id"], p["name"], p["inGeneral"], p["note"], p["sources"]) for p in self.places.listed()["projects"]],
                         [(tax, "Tax 2024", False, "", [])])                    # not used in General until the owner says so
        for bad in ("", "   ", "x" * 61, "a/b", "bell\x07", "General", "tax 2024", None, 7):
            with self.assertRaises(Refused, msg=repr(bad)):
                self.places.create(bad)
        self.places.rename(tax, "tax 2024")                                      # its own name in other letters is no clash
        trip = self.places.create("Izmir")
        with self.assertRaises(Refused):
            self.places.rename(trip, "TAX 2024")
        self.places.set_note(tax, "  My return for 2024.\x1b[31m  ")
        self.places.use_in_general(tax, True)
        self.assertEqual([(p["name"], p["note"], p["inGeneral"]) for p in self.places.listed()["projects"]],
                         [("Izmir", "", False), ("tax 2024", "My return for 2024.[31m", True)])
        with self.assertRaises(Refused):
            self.places.set_note(tax, "x" * 2001)
        with self.assertRaises(Refused):
            self.places.use_in_general(tax, "yes")
        for odd in (GENERAL, None, 999, "1", True):
            with self.assertRaises(Refused, msg=repr(odd)):
                self.places.delete(odd)
        self.places.attach(tax, self.path("tax"))
        self.places.delete(tax)
        self.assertEqual([p["name"] for p in self.places.listed()["projects"]], ["Izmir"])
        self.assertEqual(self.places.db.execute("select count(*) from attachments").fetchone()[0], 0)
        self.assertTrue(os.path.exists(self.path("tax/2024.txt")))               # the files themselves are not touched

    def test_what_is_attached_is_described_as_a_question_would_read_it(self):
        found = self.places.attach(GENERAL, self.path("notes"))
        self.assertEqual((found["kind"], found["name"], found["files"], found["leftOut"]), ("folder", "notes", 2, 1))
        self.places.attach(GENERAL, self.path("notes"))                          # once more changes nothing
        self.places.attach(GENERAL, self.path("letter.txt"))
        general = self.places.listed()["general"]
        self.assertEqual([(s["kind"], s["name"], s["files"], s["missing"]) for s in general["sources"]],
                         [("folder", "notes", 2, False), ("file", "letter.txt", 1, False)])
        with self.assertRaises(ask.Unreadable):
            self.places.attach(GENERAL, self.path("not-there"))
        with self.assertRaises(ask.Unreadable):
            self.places.attach(GENERAL, "  ")
        with self.assertRaises(Refused):
            self.places.attach(42, self.path("notes"))
        os.unlink(self.path("letter.txt"))
        self.assertEqual([s["missing"] for s in self.places.listed()["general"]["sources"]], [False, True])
        self.places.detach(GENERAL, general["sources"][1]["id"])
        tax = self.places.create("Tax")
        self.places.detach(tax, general["sources"][0]["id"])                     # not that project's: nothing is taken away
        self.assertEqual(len(self.places.listed()["general"]["sources"]), 1)

    def test_general_reads_the_projects_switched_on_for_it_and_a_project_reads_itself_only(self):
        tax, trip = self.places.create("Tax"), self.places.create("Izmir")
        self.places.attach(GENERAL, self.path("notes"))
        self.places.attach(tax, self.path("tax"))
        self.places.attach(trip, self.path("trip"))
        self.places.attach(trip, self.path("other/notes"))
        self.assertEqual(sorted(self.places.gather(None)["files"]), ["notes/lease.md", "notes/wifi.md"])
        self.places.use_in_general(trip, True)
        read = self.places.gather(None)
        self.assertEqual(sorted(read["files"]), ["Izmir/notes/todo.md", "Izmir/trip/plan.md", "notes/lease.md", "notes/wifi.md"])
        self.assertEqual((read["projects"], read["source"]["name"], read["source"]["files"], read["source"]["attached"], read["source"]["path"]),
                         (["Izmir"], "General", 4, 3, ""))
        self.assertIn("The projects: Izmir.", read["preface"])
        self.assertIn("<File>: Izmir/trip/plan.md\nFly on Friday.", read["text"])
        self.assertEqual(self.places.shown(None)["attached"], 3)
        # a project never reads General, nor another project
        self.places.set_note(tax, "My return for 2024.")
        own = self.places.gather(tax)
        self.assertEqual((list(own["files"]), own["projects"], own["source"]["name"]), (["tax/2024.txt"], [], "Tax"))
        self.assertIn('attached to the project "Tax"', own["preface"])
        self.assertTrue(own["preface"].endswith("The owner's note about this project:\nMy return for 2024.\n\n"))
        self.assertEqual(own["described"], f"Tax, 1 files, {len(own['text']):,} characters")

    def test_what_is_gone_is_left_out_and_two_of_one_name_are_told_apart(self):
        self.places.attach(GENERAL, self.path("notes"))
        self.places.attach(GENERAL, self.path("other/notes"))
        self.places.attach(GENERAL, self.path("letter.txt"))
        os.unlink(self.path("letter.txt"))
        read = self.places.gather(None)
        self.assertEqual(sorted(read["files"]), ["notes (2)/todo.md", "notes/lease.md", "notes/wifi.md"])
        self.assertEqual((len(read["missing"]), read["source"]["attached"]), (1, 2))
        self.assertIn("1 attached but not readable now", read["described"])
        empty = self.places.create("Empty")
        with self.assertRaises(ask.Unreadable) as nothing:
            self.places.gather(empty)
        self.assertIn("nothing is attached to Empty yet", str(nothing.exception))
        for source in self.places.listed()["general"]["sources"][:2]:
            self.places.detach(GENERAL, source["id"])
        with self.assertRaises(ask.Unreadable) as gone:
            self.places.gather(None)
        self.assertIn("nothing that is attached to General can be read", str(gone.exception))

    def test_the_file_is_opened_again_as_it_was_left(self):
        tax = self.places.create("Tax")
        self.places.attach(tax, self.path("tax"))
        self.places.close()
        self.places = Projects(projects.path_of(self.root / "home"))
        self.addCleanup(self.places.close)
        self.assertEqual([(p["id"], p["name"], len(p["sources"])) for p in self.places.listed()["projects"]], [(tax, "Tax", 1)])


if __name__ == "__main__":
    unittest.main()
