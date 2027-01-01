"""A few statistics over lists of numbers."""


def mean(values):
    return sum(values) / len(values)


def spread(values):
    """The largest distance of a value from the mean."""
    m = mean(values)
    return max(abs(v - m) for v in values)
