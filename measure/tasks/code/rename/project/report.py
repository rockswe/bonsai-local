from orders import calc_total, with_shipping


def summary(order):
    return f"goods {calc_total(order)}, with shipping {with_shipping(order)}"
