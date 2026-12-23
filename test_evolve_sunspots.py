import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import evolve_sunspots as e

class EvolutionTests(unittest.TestCase):
    def test_masked_gradient(self):
        rng=np.random.default_rng(77)
        model=e.new_model(rng)
        p,mask=model
        x=rng.normal(size=(5,6));y=rng.normal(size=5)
        grad=e.gradients(x,y,model)
        self.assertTrue(np.all(grad[1][~mask]==0))
        def loss():
            pred,_=e.forward(x,p)
            return np.mean((pred-y)**2)
        for group,a in enumerate(p):
            for idx in np.ndindex(a.shape):
                if group==1 and not mask[idx]: continue
                old=a[idx];a[idx]=old+1e-6;up=loss()
                a[idx]=old-1e-6;down=loss();a[idx]=old
                self.assertAlmostEqual(grad[group][idx],(up-down)/2e-6,places=6)

    def test_mutations_and_inheritance(self):
        rng=np.random.default_rng(9)
        model=e.new_model(rng)
        original=e.copy_model(model)
        moves=set()
        for _ in range(150):
            child,move=e.mutate(model,rng,16)
            p,mask=child
            n=len(p[2])
            moves.add(move)
            self.assertTrue(2<=n<=16)
            self.assertEqual(p[1].shape,(n,n))
            self.assertEqual(p[0].shape,(1,n))
            self.assertEqual(p[3].shape,(n,1))
            self.assertTrue(np.all(p[1][~mask]==0))
        self.assertEqual(moves,{'weights','edge','add_node','remove_node'})
        for before,after in zip(original[0],model[0]):
            np.testing.assert_array_equal(before,after)

    def test_learning_preserves_sparse_edges(self):
        rng=np.random.default_rng(42)
        model=e.new_model(rng)
        before=e.copy_model(model)
        x=rng.normal(size=(20,5));y=x[:,-1]
        data=(x,y,np.arange(16),np.arange(16,20),y,0.,1.)
        result=e.learn(model,data,rng,3,2)
        self.assertEqual(result[1],3)
        self.assertTrue(np.all(model[0][1][~model[1]]==0))
        self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(before[0],model[0])))

    def test_exact_resume_and_elitism(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            args=dict(seed=4,population=2,max_width=6,epochs=1,patience=1,seconds=60)
            e.run(SimpleNamespace(run=a,generations=1,**args))
            first=json.loads((a/'checkpoint.json').read_text())
            e.run(SimpleNamespace(run=a,generations=1,**args))
            e.run(SimpleNamespace(run=b,generations=2,**args))
            resumed=json.loads((a/'checkpoint.json').read_text())
            full=json.loads((b/'checkpoint.json').read_text())
            self.assertEqual(resumed['population'],full['population'])
            self.assertEqual(resumed['rng'],full['rng'])
            self.assertLessEqual(resumed['population'][0]['score'],first['population'][0]['score'])
            self.assertEqual(resumed['evaluated'],4)
            self.assertEqual(resumed['total_epochs'],4)

if __name__=='__main__': unittest.main()
