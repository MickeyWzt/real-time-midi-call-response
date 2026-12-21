"""Local regression tests with a public excerpt and artificial gaps."""
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from fy.ear import SR,BLOCK
from fy.live import Monitor
from fy.portable import EXAMPLE
from duo_lab.reference_fit import Style,fit
from duo_lab.reference_player import StyleDuet,JointEvents,hold_time
from duo_lab import reference_live

class StudyTest(unittest.TestCase):
    def test_weights_and_single_tempo(self):
        p=Style.load()
        self.assertEqual(set(p.p),{'timing','accent','fade','spread','intervals','counts'})
        self.assertAlmostEqual(p.probabilities([.23,.17],.75).sum(),1.)
        events=[dict(t=i*.25,accent=i%3-1.,drop=3.) for i in range(28)]
        model=fit([dict(events=events)])
        self.assertTrue(all(np.isfinite(a).all() for a in model.p.values()))
        self.assertGreater(hold_time(.5,1.),hold_time(.5,12.))

    def test_combined_attacks(self):
        j=JointEvents()
        j.add(.58,0.,'self')
        j.add(.54,1.,'partner')
        j.add(1.25,2.,'self')
        count,gaps,level=j.history(.88)
        self.assertEqual(count,1)
        self.assertAlmostEqual(gaps[-1],.34)
        self.assertEqual(level,1.)

    def test_live_matches_blocks(self):
        x,sr=sf.read(EXAMPLE,frames=SR*7,dtype='float32')
        self.assertEqual(sr,SR)
        p,q=StyleDuet(),StyleDuet()
        mon=Monitor(q,.5)
        y=np.zeros((BLOCK,2),'f')
        for b in x.reshape(-1,BLOCK):
            mon.callback(b[:,None],y,BLOCK,None,False)
            np.testing.assert_array_equal(y[:,0],y[:,1])
            np.testing.assert_array_equal(p.step(b)*.5,y[:,0])
        self.assertEqual(mon.total,len(p.decoder.log))
        self.assertGreater(mon.total,0)
        self.assertTrue(all('level_change_db' in e and e['at']>=e['heard_through']+.0399
                            for e in p.decoder.log))
        for _ in range(75):end=p.step(np.zeros(BLOCK,'f'))
        self.assertFalse(end.any())

    def test_cancel(self):
        with patch.object(reference_live,'start') as start,patch('builtins.input',side_effect=['1','','0']),patch('sys.argv',['live']):
            reference_live.main()
            start.assert_not_called()
