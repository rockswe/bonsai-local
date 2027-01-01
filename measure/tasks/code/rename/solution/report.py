from orders import order_total, with_shipping


def summary(order):
    return f"goods {order_total(order)}, with shipping {with_shipping(order)}"
