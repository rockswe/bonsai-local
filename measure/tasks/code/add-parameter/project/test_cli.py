import unittest

from cli import main
from greeting import greet


class Greeting(unittest.TestCase):
    def test_as_before(self):
        self.assertEqual(greet("Ada"), "Hello, Ada!")
        self.assertEqual(main(["Ada"]), "Hello, Ada!")
        self.assertEqual(main([]), "usage: cli.py NAME [GREETING]")

    def test_another_greeting(self):
        self.assertEqual(greet("Ada", greeting="Good morning"), "Good morning, Ada!")
        self.assertEqual(main(["Ada", "Good morning"]), "Good morning, Ada!")
