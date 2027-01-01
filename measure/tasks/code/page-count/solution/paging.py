"""Cutting a list of results into pages."""


def page_count(total, per_page):
    """How many pages are needed to show `total` results, `per_page` on each."""
    return (total + per_page - 1) // per_page


def page(items, number, per_page):
    """The items of page `number` (the first page is 1)."""
    start = (number - 1) * per_page
    return items[start:start + per_page]
