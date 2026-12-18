import json
from pathlib import Path
import re
import unittest
import numpy as np
import soundfile as sf
import torch
from fy.ear import BLOCK,SR,F,Ear,at48,features
from fy.eval import load
from fy.jam import Duet,render
from fy.instrument import OPEN,Pluck,Strings,loudness,play
from fy.train import future
from fy.hands import Hands
from fy.rhythm import Brush
from fy.paths import REPORTS,LISTEN,MODELS
from fy.page import TRACKS


class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load()
        cls.rng = np.random.default_rng(34)

    def test_conversion_uses_no_future_samples(self):
        a = self.rng.normal(size=88200).astype('f')
        b = a.copy()
        b[44100:] *= -1
        np.testing.assert_array_equal(at48(a,44100)[:SR],at48(b,44100)[:SR])

    def test_streaming_features(self):
        a = self.rng.normal(size=BLOCK*75).astype('f')
        ear = Ear()
        mono = np.concatenate([ear.push(x) for x in a.reshape(-1,BLOCK)])
        np.testing.assert_allclose(features(a),mono,atol=2e-6)

    @torch.inference_mode()
    def test_state_matches_full_pass_and_missing_future(self):
        x = torch.tensor(self.rng.normal(size=(1,2,140,F)),dtype=torch.float32)
        batch = self.net(x,stream=True)
        state = None
        chunks = []
        for part in x.split([12,1,7,61,59],dim=2):
            v = self.net(part,state,stream=True)
            state = v[-1]
            chunks.append(v)
        for k in range(3):
            np.testing.assert_allclose(torch.cat([v[k] for v in chunks],dim=2).numpy(),
                                       batch[k].numpy(),atol=2e-5)
        x[:,:,80:]=0
        other = self.net(x,stream=True)
        for k in range(3):
            torch.testing.assert_close(other[k][:,:,:80],batch[k][:,:,:80])

    def test_target_time_and_partner(self):
        y = torch.zeros(1,2,25,62)
        y[0,1,8,0] = 1
        nxt,_ = future(y)
        self.assertEqual(torch.where(nxt[0,0,:,0]>0)[0].tolist(),[5,6])
        self.assertTrue((nxt[0,1]==0).all())

    def test_silence_never_starts(self):
        y,events,_ = render(np.zeros(SR*3,'f'),self.net)
        self.assertEqual(events,[])
        self.assertFalse(np.any(y))

    def test_prefix_and_stop(self):
        x,_ = sf.read(LISTEN/'guitar-3.wav',frames=SR*7,dtype='float32')
        x = x.mean(1)
        a,_,_ = render(x,self.net)
        x[4*SR:]=0
        b,log,_ = render(x,self.net)
        np.testing.assert_array_equal(a[:4*SR],b[:4*SR])
        self.assertGreater(np.max(np.abs(a-b)),.001)
        self.assertTrue(log)
        self.assertLess(log[-1]['at'],4.4)
        for e in log:
            self.assertGreaterEqual(e['at']-e['heard_through'],.03999)

    def test_bad_input_rejected(self):
        d = Duet(self.net)
        for x in [np.zeros(128),np.zeros((BLOCK,2)),np.full(BLOCK,np.nan)]:
            with self.assertRaises(ValueError):
                d.step(x)


class Guitar(unittest.TestCase):
    def test_invalid_frets(self):
        with self.assertRaises(ValueError):
            Pluck(.2,5,60,.75,.5)

    def test_new_pluck_does_not_cut_other_strings(self):
        a,b,c = Pluck(0,0,40,.46,.61),Pluck(0,1,45,.5,1.),Pluck(.12,0,42,.6,.17)
        combined,low,high = play([a,b,c]),play([a,c]),play([b])
        np.testing.assert_allclose(combined,high+np.pad(low,(0,len(high)-len(low))),atol=1e-6)
        self.assertGreater(high[SR//2:SR*3//4].std(),.001)

    def test_all_chord_shapes_and_directions(self):
        hands,brush = Hands(7),Brush()
        for chord in range(24):
            for up in (True,False):
                notes = brush.sweep(hands,chord,0,.32,.5,up)
                self.assertIn(len(notes),(3,4))
                strings = [n.string for n in notes]
                self.assertEqual(strings,sorted(set(strings),reverse=up))
                self.assertLess(notes[-1].time,.066)
                self.assertGreater(notes[-1].time,.01)

    def test_three_guitars(self):
        levels = []
        for i in (1,2,3):
            x,sr = sf.read(LISTEN/f'guitar-{i}.wav',dtype='float32')
            self.assertEqual(sr,SR)
            levels.append(loudness(x))
        self.assertLess(np.ptp(levels),.1)

    @unittest.skipUnless((LISTEN/'03-ballad-human.wav').exists(),'requires the earlier isolated recording')
    def test_original_and_current_human_parts_match(self):
        parts = [sf.read(LISTEN/(stem+'-human.wav'),dtype='int16')[0] for stem in ['03-ballad','05-nylon']]
        # Matching each human-AI pair can change global level; timing and content must remain.
        self.assertGreater(np.corrcoef(parts[0][:,0],parts[1][:,0])[0,1],.99999)


class Data(unittest.TestCase):
    def test_partitions(self):
        doc = json.loads((REPORTS/'corpus.json').read_text())
        self.assertEqual(len(doc['excluded']),1)
        gs = [r for r in doc['pairs'] if r['kind']=='gs']
        self.assertEqual({r['name'][:2] for r in gs if r['split']=='train'},{'00','01','02','03'})
        self.assertFalse(set(doc['held_arrangements']) & {r['name'][3:] for r in gs if r['split']=='train'})
        duets = [r for r in doc['pairs'] if r['kind']=='duet']
        songs = {}
        for r in duets:
            name = re.sub(r' (2nd|3rd)$','',r['name'])
            self.assertEqual(songs.setdefault(name,r['split']),r['split'])
            self.assertEqual(r['split']=='test',name.startswith('test/'))

    def test_all_listening_files(self):
        page = (LISTEN/'index.html').read_text(encoding='utf8')
        files = re.findall(r'"file": "([^"]+.wav)"', page)
        self.assertEqual(len(files),20)
        for f in files:
            x,sr = sf.read(LISTEN/f,dtype='float32')
            self.assertEqual(sr,SR)
            self.assertEqual(x.shape[1],2)
            np.testing.assert_array_equal(x[:,0],x[:,1],err_msg=f)
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue(.01<abs(x).max()<.999)
        self.assertTrue((LISTEN/'credits.txt').is_file())

    def test_published_fork_prefix(self):
        a,b,c = [sf.read(LISTEN/f'fork-{name}.wav',dtype='int16')[0]
                 for name in ('continue','change','stop')]
        for branch in (b,c):
            np.testing.assert_array_equal(a[:10*SR],branch[:10*SR])
            self.assertFalse(np.array_equal(a[11*SR:],branch[11*SR:]))
