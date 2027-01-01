"""A few statistics over lists of numbers."""


def mean(values):
    return sum(values) / len(values) if values else 0.0


def spread(values):
    """The largest distance of a value from the mean."""
    if not values:
        return 0.0
    m = mean(values)
    return max(abs(v - m) for v in values)
