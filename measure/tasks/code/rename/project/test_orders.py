import unittest

import orders
import report


class Orders(unittest.TestCase):
    ORDER = [(2, 250), (1, 1000)]

    def test_the_new_name(self):
        self.assertEqual(orders.order_total(self.ORDER), 1500)
        self.assertFalse(hasattr(orders, "calc_total"))

    def test_the_rest_still_works(self):
        self.assertEqual(orders.with_shipping(self.ORDER), 2000)
        self.assertEqual(report.summary(self.ORDER), "goods 1500, with shipping 2000")
