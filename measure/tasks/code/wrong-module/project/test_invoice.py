import unittest

from invoice import render, total


class Invoices(unittest.TestCase):
    LINES = [("Pen", 1.10), ("Book", 19.99), ("Bag", 4.35)]

    def test_total(self):
        self.assertEqual(total(self.LINES), 2544)

    def test_render(self):
        self.assertEqual(render(self.LINES), "Pen: 1.10\nBook: 19.99\nBag: 4.35\nTotal: 25.44")
