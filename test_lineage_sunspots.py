import unittest
import numpy as np
import evolve_sunspots as e
import lineage_sunspots as l
from ratchet import forward


class LineageTests(unittest.TestCase):
    def test_preserve_forecast(self):
        rng = np.random.default_rng(3)
        original = e.new_model(rng, 10)
        x = rng.normal(size=(12,24))
        for target in (150,175,200):
            expanded = l.grow(original,rng,target)
            self.assertEqual(l.parameter_count(expanded), target)
            np.testing.assert_allclose(forward(x, original[0])[0], forward(x, expanded[0])[0], atol=1e-14)
            self.assertTrue(np.all(expanded[0][1][~expanded[1]]==0))

    def test_bounded_mutation(self):
        rng = np.random.default_rng(4)
        a = l.fresh(rng, 180)
        for i in range(100):
            a = l.mutate(a,rng,disruptive=i%2==0)
            self.assertTrue(l.MIN_PARAMS <= l.parameter_count(a) <= l.MAX_PARAMS)
            self.assertTrue(np.all(a[0][1][~a[1]]==0))

    def test_selection_retains_best(self):
        rng = np.random.default_rng(5)
        a=e.packed(l.fresh(rng,150),31.,1,1.,'fresh')
        b=e.packed(l.fresh(rng,200),30.,1,1.,'fresh')
        c=e.packed(l.fresh(rng,175),29.,1,1.,'fresh')
        self.assertEqual(l.select([a,b],c,2),[c,b])


if __name__ == '__main__':
    unittest.main()
