"""Helpers for titles."""

import re


def slugify(title):
    """A title as the last part of a web address.

    Lower case; every run of characters that are not letters or digits becomes one hyphen;
    no hyphen at the start or at the end. "Hello, World!" -> "hello-world".
    """
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
