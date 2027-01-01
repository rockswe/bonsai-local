"""An invoice is a list of (description, price) lines."""

from money import show, to_cents


def total(lines):
    return sum(to_cents(price) for _, price in lines)


def render(lines):
    rows = [f"{name}: {show(to_cents(price))}" for name, price in lines]
    return "\n".join(rows + [f"Total: {show(total(lines))}"])
