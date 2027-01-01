"""Orders are lists of (quantity, unit price in cents)."""


def calc_total(order):
    return sum(quantity * price for quantity, price in order)


def with_shipping(order, shipping=500):
    return calc_total(order) + shipping
