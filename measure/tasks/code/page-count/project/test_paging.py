import unittest

from paging import page, page_count


class Paging(unittest.TestCase):
    def test_page_count(self):
        self.assertEqual(page_count(11, 5), 3)
        self.assertEqual(page_count(10, 5), 2)
        self.assertEqual(page_count(1, 5), 1)
        self.assertEqual(page_count(0, 5), 0)

    def test_page(self):
        self.assertEqual(page(list(range(12)), 3, 5), [10, 11])
