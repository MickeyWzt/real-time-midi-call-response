"""Streaming checks using only the distributed package. No input device or torch."""
import unittest

import numpy as np
import soundfile as sf

from fy.ear import BLOCK, SR, at48
from fy.jam import Duet, render
from fy.live import Converter, Monitor
from fy.portable import EXAMPLE


class Portable(unittest.TestCase):
    def test_resampling_boundaries(self):
        x = np.random.default_rng(9).normal(size=1764*24).astype('f')
        convert = Converter(44100, SR)
        out = np.concatenate([convert(block) for block in x.reshape(-1,1764)])
        np.testing.assert_allclose(out, at48(x,44100),rtol=0,atol=2e-6)

    def test_duplex_matches_one_block_at_a_time(self):
        x,rate = sf.read(EXAMPLE,frames=SR*8,dtype='float32')
        self.assertEqual(rate,SR)
        # Live warms up on one silent block before opening the stream.
        expected,events,_ = render(np.pad(x,(BLOCK,0)))
        duet = Duet()
        duet.step(np.zeros(BLOCK,'f'))
        mon = Monitor(duet,.55,rate,channel=2)
        src = np.stack((np.zeros_like(x),x),axis=1)
        out = np.full_like(src,np.nan)
        for i in range(0,len(x),BLOCK):
            mon.callback(src[i:i+BLOCK],out[i:i+BLOCK],BLOCK,None,i==BLOCK)
        np.testing.assert_array_equal(out[:,0],expected[BLOCK:]*.55)
        np.testing.assert_array_equal(out[:,1],out[:,0])
        self.assertGreater(mon.total,0)
        self.assertEqual(mon.total,len(events))
        self.assertEqual(mon.errors,1)
        self.assertFalse(duet.decoder.log)

    def test_silent_channel_and_abort(self):
        mon = Monitor(Duet(),.55,44100)
        src = np.zeros((1764,2),'f')
        src[:,1] = np.random.default_rng(8).normal(size=len(src))
        out = np.empty((1764,1),'f')
        for _ in range(50):
            mon.callback(src,out,1764,None,False)
            self.assertFalse(np.any(out))
        self.assertEqual(mon.peak,0)
        out.fill(1)
        with self.assertRaises(ValueError):
            mon.callback(src,out,1763,None,False)
        self.assertFalse(np.any(out))


if __name__=='__main__':
    unittest.main()
