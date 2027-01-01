"""Amounts of money, kept as whole cents."""


def to_cents(amount):
    """A price such as 19.99 as a whole number of cents."""
    return round(amount * 100)


def show(cents):
    """Cents as text: 1999 -> '19.99'."""
    return f"{cents // 100}.{cents % 100:02d}"
