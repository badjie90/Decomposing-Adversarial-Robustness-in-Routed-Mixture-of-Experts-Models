import unittest
import numpy as np
from evaluate import parse_power, Power
from compare import values
from metrics import bootstrap_weights, summarize_runs

class Core(unittest.TestCase):
    def test_power(self):
        for line,value in [('VDD_IN 5000mW/4900mW',5),('VDD_IN 8924mW/8500mW/9000mW',8.924),('VDD_IN 5000/4900',5),('VDD_IN 5W/4W/6W',5)]: self.assertAlmostEqual(parse_power(line),value)
        self.assertIsNone(parse_power('VDD_SOC 5000/4900'))
        with self.assertRaises(ValueError): parse_power('VDD_IN -1mW/10mW')
    def test_energy(self):
        p=Power(None); p.samples=[(i/10,5.) for i in range(21)]; p.wait=lambda _:None
        self.assertAlmostEqual(p.energy(.15,1.85),8.5)
        p.samples=[(0,5),(1,5),(2,5)]
        with self.assertRaises(RuntimeError): p.energy(.15,1.85)
    def test_metrics(self):
        y=np.array([[0,1,0],[1,0,1],[1,1,1],[0,0,0]]); c=np.array([[.8,.2],[.2,.8],[.7,.3],[.7,.3]]); a=c.copy(); a[0]=a[0,::-1]; pc=y*.8+.1; pa=pc.copy(); pa[0,1]=.1
        d=dict(labels=y,alpha_clean=c,alpha_adv=a,probs_CC=pc,probs_AA=pa); r=values(d,np.ones((1,4)))
        self.assertAlmostEqual(r['route_asr'][0],.25); self.assertAlmostEqual(r['routing_l1_shift'][0],.3); self.assertAlmostEqual(r['clean_macro_f1'][0],1.); self.assertGreater(r['delta_full_f1'][0],0)
        w=bootstrap_weights(4,20,20261029); b=values(d,w); z=summarize_runs(np.array([0.]),np.stack([b['route_asr']-b['route_asr']])); self.assertEqual(z.ci_high,0.)
if __name__=='__main__': unittest.main()
