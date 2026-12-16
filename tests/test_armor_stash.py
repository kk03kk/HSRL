import unittest

import numpy as np

from tools.high_pressure.direct_v2.armor_stash import choose


class ArmorStashTest(unittest.TestCase):
    def test_legal_order(self):
        # Two copies in hand, a nonexistent illegal alternative, and a tie.
        for top in (46, 53, 62, 69):
            z = np.zeros(335)
            z[[46, 53, 62, 69]] = 9
            z[top] = 10
            z[[8, 54, 174]] = 6
            z[5] = 7
            m = np.ones_like(z, dtype=bool)
            m[5] = False
            hand = [17, 19, 17] + [0] * 13
            args = {"play": 46, "positions": 8, "end": 0, "stash_id": 17}
            self.assertEqual(choose(z, m, hand, 6, **args), 8)
            self.assertEqual(choose(z, m, hand, 5, **args), top)
            self.assertEqual(choose(z, m, hand, 2, **args), top)
            m[0] = False
            self.assertEqual(choose(z, m, hand, 8, **args), top)

    def test_other_card_and_end(self):
        z = np.zeros(335)
        m = np.zeros_like(z, dtype=bool)
        m[[0, 46]] = True
        z[46] = 3
        args = {"play": 46, "positions": 8, "end": 0, "stash_id": 17}
        self.assertEqual(choose(z, m, [17], 9, **args), 0)
        self.assertEqual(choose(z, m, [10], 9, **args), 46)
        m[46] = False
        with self.assertRaises(ValueError):
            choose(z, m, [10], 9, **args)
