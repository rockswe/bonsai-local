import unittest

from stats import mean, spread


class Stats(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3]), 2)
        self.assertEqual(mean([]), 0.0)

    def test_spread(self):
        self.assertEqual(spread([1, 2, 6]), 3)
        self.assertEqual(spread([]), 0.0)
