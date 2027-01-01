import unittest

from text import slugify


class Slugs(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")
        self.assertEqual(slugify("  Many   spaces  "), "many-spaces")
        self.assertEqual(slugify("Already-a-slug"), "already-a-slug")
        self.assertEqual(slugify("C++ in 21 days"), "c-in-21-days")
        self.assertEqual(slugify(""), "")
