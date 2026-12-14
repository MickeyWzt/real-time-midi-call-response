"""End-to-end regression tests with only the bundled recordings and models."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf
from studio.engine import respond, read_audio, warmup, wav, ROOT
from studio.library import sample, catalog
from studio.voice import layers, active_level
from studio.compose import MODES,compose
from studio.events import Touch
from studio.listen import analyze
from studio.strings import TUNING


def render(key,**kwargs):
    return respond(*sample(key)[:2],**kwargs)


class Guitar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def check_result(self,r):
        self.assertTrue(r.events)
        self.assertGreater(len(r.plan.gestures),1)
        self.assertTrue(np.isfinite(r.reply).all())
        self.assertLessEqual(abs(r.reply).max(),.949)
        self.assertGreater(active_level(r.reply,r.rate),1.e-5)
        self.assertEqual(len(r.routes),len(r.plan.gestures))
        self.assertTrue(all(0<=a['source']<len(r.events) for a in r.routes))
        info=json.loads(json.dumps(r.describe(),allow_nan=False))
        self.assertEqual(info['instrument'],'current recording')
        for group in (r.events,r.plan.gestures):
            prev=None
            for g in group:
                self.assertGreater(g.duration,0.)
                self.assertGreaterEqual(g.t,0)
                if prev:
                    self.assertGreater(g.t,prev.t)
                if g.linked:
                    self.assertEqual(prev.source+1,g.source)
                    self.assertTrue(g.multi)
                used=set()
                for string,note in g.strings:
                    self.assertIn(string,range(6))
                    self.assertIn(note-TUNING[string],range(25))
                    self.assertNotIn(string,used)
                    used.add(string)
                if len(used)<=2:
                    self.assertIsNone(g.up)
                prev=g

    def test_catalog_all_modes(self):
        self.assertGreaterEqual(len(catalog()),10)
        for row in catalog():
            x,s,*_=sample(row['id'])
            original=x.copy()
            main=respond(x,s)
            for mode in MODES:
                with self.subTest(k=row['id'],mode=mode):
                    r=main if mode=='answer' else respond(x,s,mode,events=main.events)
                    self.check_result(r)
                    self.assertEqual(r.plan.mode,mode)
            self.assertTrue(np.array_equal(x,original))

    def test_strokes_and_register(self):
        for k in ('eight-strokes','rapid'):
            r=render(k)
            self.assertEqual([e.label for e in r.events],'C C G G Am Am F F'.split())
            self.assertEqual([e.up for e in r.events],[False,True]*4)
            self.assertTrue(all(len(g.strings)>=3 for g in r.plan.gestures))
        r=render('string-skips')
        self.assertEqual(r.events[1].notes[0]-r.events[0].notes[0],24)
        self.assertEqual(r.events[-1].label,'Em')
        self.assertTrue(r.plan.gestures[-1].multi)
        self.assertGreaterEqual(np.ptp([g.notes[-1] for g in r.plan.gestures]),12)

    def test_real_groups_remain_connected(self):
        r=render('groove')
        self.assertEqual([g.label for g in r.events],['G']*11+['C']*11+['D']*11)
        self.assertGreater(sum(g.linked for g in r.plan.gestures),9)
        self.assertNotEqual([g.label for g in r.events],[g.label for g in r.plan.gestures])
        self.assertEqual(r.plan.gestures[-1].label,'G')
        for i,g in enumerate(r.plan.gestures):
            if g.linked:
                a,b=r.events[g.source],r.events[g.source-1]
                self.assertAlmostEqual(g.t-r.plan.gestures[i-1].t,a.capture-b.capture,places=5)
                self.assertEqual(r.routes[i]['route'],'continuous')

    def test_moving_pitches(self):
        r=render('bend')
        self.assertEqual([g.notes for g in r.events],[(76,)])
        self.assertEqual(r.events[0].articulation,'bend-like')
        self.assertTrue(any(a['route']=='pitch-path' for a in r.routes))
        r=render('double')
        self.assertEqual(len(r.events),1)
        self.assertTrue(all(len(g.notes)==2 for g in r.plan.gestures))
        self.assertEqual(r.events[0].articulation,'moving-pair')
        self.assertEqual(len(r.events[0].pitch_paths),2)
        for _,path in r.events[0].pitch_paths:
            self.assertGreater(np.ptp([d for t,d in path]),.70)

    def test_three_strings_one_motion(self):
        r=render('triple')
        self.assertEqual(len(r.events),1)
        item=r.events[0]
        self.assertEqual(item.articulation,'moving-chord')
        self.assertEqual(len(item.pitch_paths),3)
        self.assertEqual({s for s,_ in item.pitch_paths},{s for s,_ in item.strings})
        self.assertTrue(any(np.ptp([d for t,d in path])>.70 for _,path in item.pitch_paths))
        self.assertTrue(all(len(g.strings)==3 for g in r.plan.gestures))
        self.check_result(r)

    def test_mixed_call(self):
        grip=((0,40),(1,47),(2,52),(3,55),(4,59),(5,64))
        mixed=[Touch(0,.3,grip,root=4,quality='m',up=False,source=0),
               Touch(.3,.22,((3,55),),source=1),Touch(.55,.20,((4,59),),source=2),
               Touch(.8,.3,grip,root=4,quality='m',up=True,source=3)]
        for mode in MODES:
            for seed in range(8):
                plan=compose(mixed,mode,seed)
                self.assertTrue(any(g.multi for g in plan.gestures))
                self.assertTrue(any(not g.multi for g in plan.gestures))

    def test_reproducible_variations(self):
        a,b,c=(render('drive',seed=i) for i in (537,537,538))
        self.assertTrue(np.array_equal(a.reply,b.reply))
        self.assertFalse(np.array_equal(a.reply,c.reply))
        self.assertTrue(np.array_equal(a.reply,render('drive',events=a.events,seed=537).reply))

    def test_stereo_source_only(self):
        x,s,*_=sample('acoustic')
        # Anti-phase signals would cancel with naive stereo averaging.
        stereo=np.stack([x,-x],1)
        r=respond(stereo,s)
        self.assertLess(abs(r.reply.sum(1)).max(),1.e-6)
        self.assertTrue(np.array_equal(r.track('dialogue')[:len(stereo)],stereo))
        other=stereo.copy()
        other[:,0]=0
        r=respond(other,s)
        self.assertEqual(float(abs(r.reply[:,0]).max()),0.)
        self.assertGreater(float(abs(r.reply[:,1]).max()),.01)
        z=stereo[20000:35800]
        np.testing.assert_allclose(z,np.sum(layers(z,s,[52,57,61,64]),axis=0),atol=1.e-6)

    def test_invalid_and_empty_takes(self):
        for x in (np.zeros(45000),np.zeros(0),np.zeros((48,3)),np.full(4800,np.nan),
                  np.zeros(46*12000),np.full(900,np.inf)):
            with self.assertRaises(ValueError):
                respond(x,12000)
        with self.assertRaises(ValueError):
            render('bend',seed=-7)
        with self.assertRaises(ValueError):
            render('bend',mode='unknown')
        for buf in (wav(np.zeros(5000),8000),wav(np.zeros((48000,3)),48000)):
            with self.assertRaises(ValueError):
                read_audio(io.BytesIO(buf))

    def test_gated_noise(self):
        rng=np.random.default_rng(551)
        for sr in (44100,48000):
            x=rng.normal(0,.027,sr)
            x[:sr//5]=0.
            self.assertEqual(analyze(x,sr),[])

    def test_overload_preserves_input_and_warning(self):
        x,s,*_=sample('acoustic')
        over=np.clip(x*2/max(abs(x)),-1.,1.)
        r=respond(over,s)
        self.assertGreater(r.full_scale,.002)
        self.assertIn('过载',r.describe()['warning'])
        self.assertTrue(np.array_equal(r.audio,over))
        self.assertEqual(render('acoustic').warning,'')
        self.check_result(r)

    def test_clipped_noise_cannot_supply_a_chord(self):
        from scipy.signal import chirp
        from studio.recovery import recover_chord
        sr=12000
        t=np.arange(sr*2)/sr
        rng=np.random.default_rng(9073)
        controls=[np.ones_like(t),chirp(t,80,1.9,600),
                  rng.normal(size=len(t)),np.cumsum(rng.normal(size=len(t)))]
        controls.extend(np.sin(t*2*np.pi*f) for f in (50.,60.,82.41,110.,146.8,196.,246.94,329.63,440.))
        for source in controls:
            for level in (1.3,2.8,4.,9.):
                x=np.clip(source/abs(source).max()*level*np.exp(-t*.66),-1.,1.)
                x=np.pad(x,(2100,1800)).astype('f')
                self.assertEqual(recover_chord(x,sr,-58),[])

    def test_save_unique_and_bounded(self):
        r=render('bend',name='../测试 / 铺满 ?*')
        with tempfile.TemporaryDirectory() as folder:
            d1,d2=r.save(folder),r.save(folder)
            self.assertNotEqual(d1,d2)
            self.assertEqual(d1.parent,Path(folder))
            self.assertEqual({p.name for p in d1.iterdir()},{'input.wav','reply.wav','dialogue.wav','performance.json'})
            self.assertEqual(sf.info(d1/'reply.wav').subtype,'PCM_24')
            desc=json.loads((d1/'performance.json').read_bytes())
            self.assertTrue(desc['call'][0]['strings'][0]['path'])

    def test_local_numeric_weights(self):
        for key in ('contact','ear','strings','hand','brush','phrasing'):
            with np.load(ROOT/'models'/(key+'.npz'),allow_pickle=False) as weights:
                self.assertGreaterEqual(len(weights.files),4)
                for item in weights.files:
                    self.assertTrue(np.isfinite(weights[item]).all())
