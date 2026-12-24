import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import growth_sunspots as g

class GrowthTests(unittest.TestCase):
    def test_plateau_bonus(self):
        self.assertEqual(g.pressure(30,31,50,15),0)
        self.assertEqual(g.pressure(30,30,14,15),0)
        self.assertGreater(g.pressure(30,30,20,15),0)
        self.assertEqual(g.pressure(30,30,100,15),6)

    def test_growth_does_not_replace_accuracy_champion(self):
        rng=np.random.default_rng(3)
        small=g.e.packed(g.e.new_model(rng,3),30.,1,1.,'a')
        large=g.e.packed(g.e.new_model(rng,12),31.,1,1.,'b')
        self.assertLess(g.adjusted(small,0,16),g.adjusted(large,0,16))
        self.assertLess(g.adjusted(large,6,16),g.adjusted(small,6,16))
        chosen=g.survivors([small,large],small,6,16,2)
        self.assertIs(chosen[0],small)
        self.assertIs(chosen[1],large)

    def test_weekly_split_and_causal_windows(self):
        d,_,origins,targets,dates=g.weekly_data(g.b.ROOT/'data/sunspots-daily.csv')
        x,y,tr,dev,actual,mu,sd=d
        self.assertTrue(np.all(targets-origins==365))
        self.assertTrue(np.all(origins>=719))
        self.assertTrue(np.all(dates[targets[tr]]<np.datetime64('2000-01-01')))
        self.assertTrue(np.all(dates[targets[dev]]>=np.datetime64('2000-01-01')))
        self.assertTrue(np.all(dates[targets[dev]]<np.datetime64('2014-01-01')))
        self.assertTrue(len(tr)>2*len(g.monthly_data()[0][2]))
        self.assertEqual(x.shape[1],24)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(y*sd+mu,actual)
        self.assertAlmostEqual(x[tr].mean(),0.,places=10)

    def test_resume_and_champion(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            kw=dict(dataset='monthly',seed_checkpoint=None,seed=4,population=2,max_width=6,
                    epochs=1,patience=1,growth_patience=2,seconds=60)
            g.run(SimpleNamespace(run=a,generations=1,**kw))
            initial=json.loads((a/'checkpoint.json').read_text())
            g.run(SimpleNamespace(run=a,generations=1,**kw))
            g.run(SimpleNamespace(run=b,generations=2,**kw))
            resumed=json.loads((a/'checkpoint.json').read_text())
            full=json.loads((b/'checkpoint.json').read_text())
            self.assertEqual(resumed['population'],full['population'])
            self.assertEqual(resumed['rng'],full['rng'])
            self.assertEqual(resumed['champion'],full['champion'])
            self.assertLessEqual(resumed['champion']['score'],initial['champion']['score'])

if __name__=='__main__': unittest.main()
