import io
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from studio import earmatch as ear,follow,personal
from studio.engine import ROOT,transcribe,infer_profile
from studio.session import Studio
from studio.musicbook import MusicBook
from studio.timefeel import feel_from
from studio.backing import Backing
from tests.test_band import replay,melody

class Matching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.s=sf.read(ROOT/'examples/rapid/input.wav',dtype='float32')
        cls.seq=transcribe(cls.x,cls.s).notes
        cls.p=infer_profile(cls.x,cls.s,cls.seq)
        cls.row=personal.observe(cls.x,cls.s,cls.seq,cls.p,feel_from(cls.seq),0.)
        m=ear.measure(cls.x,cls.s,cls.seq,cls.p)
        assert m and m['answer'] and m['backing']
        cls.a=dict(cls.row['tone'],mirror=m)
        cls.b=dict(cls.a,mirror=ear.measure(cls.x*.85,cls.s,cls.seq,cls.p))

    def test_training_guards_and_alternate_selection(self):
        a,b=self.a,self.b
        self.assertTrue(ear.fit([a,b]).ready)
        self.assertEqual(ear.fit([a,a,a]).rounds,1)
        self.assertIs(personal.Memory((),(a,a)).apply(self.p,self.row.copy()),self.p)
        self.assertIs(personal.Memory((),(a,b),False).apply(self.p,self.row.copy()),self.p)
        group=personal.Memory((),(a,b))
        for reason in ('本场音色已锁定','手动音色','过载','音高证据不足'):
            self.assertIs(group.apply(self.p,dict(tone=None,reason=reason)),self.p)
        self.assertIsNotNone(group.apply(self.p,dict(tone=None,reason='有效起音不足')).learned)
        for t in [dict(a,drive=.9),dict(a,family='nylon')]:
            row=dict(tone=t)
            self.assertIs(group.apply(self.p,row),self.p)
            self.assertIsNone(row['tone'])
        with patch.object(ear,'params',return_value=None):
            self.assertIs(group.apply(self.p,self.row.copy()),self.p)

    def test_filter_preserves_pitch_duration_level_and_silence(self):
        for sr in (24000,44100,48000):
            x=melody(sr)
            stereo=np.stack([x,x*.73],1)
            f=ear.condition(ear.fit([self.a,self.b]),60.,0.)
            log={}
            y=ear.apply(stereo,sr,np.arange(8)*.25,f,log)
            self.assertLessEqual(log['personal_tone']['peak_db'],8.)
            self.assertEqual(y.shape,stereo.shape)
            self.assertTrue(np.isfinite(y).all())
            self.assertNotEqual(float(np.max(abs(stereo-y))),0.)
            self.assertAlmostEqual(float(np.std(stereo)/np.std(y)),1.,places=3)
            self.assertEqual(int(abs(np.fft.rfft(y[:,0])).argmax()),660)
            self.assertFalse(ear.apply(x*0,sr,[0.],f).any())

    def test_old_library_rebuild_restart_erase_and_keep_off(self):
        with tempfile.TemporaryDirectory() as root:
            b=MusicBook(root)
            b.edit(dict(action='create',player='Test',guitar='A'))
            k=b.owner['id']
            self.assertTrue(b.owner['matching'])
            b.save('old',self.x,self.s,self.row)
            item=b.listing()['items'][0]
            self.assertTrue(item['compare'])
            b.edit(dict(action='compare',rig=k,item=item['id']))
            self.assertEqual(b.summary()['stats']['comparison']['rounds'],1)
            self.assertEqual(b.summary()['stats']['phrases'],1)
            b.edit(dict(action='settings',rig=k,learning=True,matching=True,keep=False,imports=False))
            for _ in range(2):
                b.save('other',self.x*.85,self.s,self.row,profile=self.p,events=self.seq,background=True)
                b.flush()
            self.assertFalse(b.listing()['items'][0]['playable'])
            self.assertEqual(len(b.memory.tones),2)
            self.assertEqual(b.summary()['stats']['comparison']['rounds'],2)
            self.assertNotIn('mirror',self.row['tone'])
            other=MusicBook(root)
            other.edit(dict(action='select',rig=k))
            self.assertTrue(other.memory.apply(self.p,self.row.copy()).learned.ready)
            other.edit(dict(action='erase',rig=k,item=item['id']))
            self.assertEqual(other.memory.reference['rounds'],1)
            other.edit(dict(action='forget',rig=k))
            self.assertEqual(other.memory.reference['rounds'],0)
            self.assertEqual(other.memory.describe()['phrases'],2)
            self.assertRaises(ValueError,other.edit,dict(action='compare',rig=k,item=item['id']))

    def test_identical_gestures_and_isolated_audition(self):
        with tempfile.TemporaryDirectory() as root:
            st=Studio(root)
            st.book.edit(dict(action='create',player='Test',guitar='A'))
            for n,t in enumerate([self.a,self.b]):
                st.book.save(str(n),self.x,self.s,dict(self.row,tone=t))
            data=(ROOT/'examples/rapid/input.wav').read_bytes()
            r=st.command('/api/upload',{},data)
            self.assertEqual(r['personal_tone']['rounds'],2)
            self.assertTrue(r['can_compare_tone'])
            buf=st.media('rig-test',r['revision'])
            v,s=sf.read(io.BytesIO(buf),dtype='float32')
            self.assertEqual(s,ear.RATE)
            first,base,learned=v.reshape(3,-1)
            self.assertGreater(np.max(abs(base-learned)),.0001)
            self.assertTrue(np.allclose(np.linalg.norm(v.reshape(3,-1),axis=1),np.linalg.norm(first),rtol=.001))
            self.assertEqual(len(st.book.listing()['items']),2)
            self.assertIsNone(st.current.result.measured_profile.learned)
            self.assertIsNotNone(st.current.result.profile.learned)
            self.assertRaises(ValueError,st.media,'rig-test',r['revision']-1)
            st.reference=st.current.result.profile
            locked=st.command('/api/upload',{},data)
            self.assertFalse(locked['can_compare_tone'])
            self.assertRaises(ValueError,st.media,'rig-test',locked['revision'])
            st.reference=None
            st.book.edit(dict(action='create',player='Test',guitar='B'))
            self.assertEqual(st.book.memory.reference['rounds'],0)

    def test_history_in_realtime_band_keeps_onsets_and_mic_separate(self):
        b=SimpleNamespace(memory=personal.Memory((),(self.a,self.b)),owner=None)
        sr=48000
        x=melody(sr)
        e,y=replay(x,sr,book=b)
        old,z=replay(x,sr,book=SimpleNamespace(memory=personal.Memory(),owner=None))
        self.assertEqual(e.band.describe()['references'],2)
        self.assertEqual(e.band.late,0)
        self.assertGreater(max(abs(y-z)),.0001)
        self.assertEqual(list(e.band.stroke_log),list(old.band.stroke_log))
        self.assertTrue(np.isfinite(y).all())


class Follower(unittest.TestCase):
    def test_all_major_minor_changes_and_transpositions(self):
        self.assertIsNotNone(follow.model())
        for root in range(12):
            for third in (3,4):
                rows=[(t,[48+root+(third if t<.24 else 0)],-1,1.) for t in [.42,.35,.28,.20,.13,.06]]
                change=follow.Tracker().decide(rows,.5,1.,.5,((root+5)%12,4))
                self.assertEqual(change,(root,third))
        with patch.object(follow,'model',return_value=None):
            self.assertIsNone(follow.Tracker().decide(rows,.5,1.,.5,None))

    def test_conflicting_sustain_softens_no_change_to_already_played_audio(self):
        y=np.ones(2000,'f')
        deck=SimpleNamespace(now=200,band_notes=((0,y),))
        b=SimpleNamespace(bass=(0,0),deck=deck,sr=1000,step=500,damped=0,
             history=[(130,[60],-1,1.),(200,[61],-1,1.)])
        Backing._listen_to_bass(b,200)
        self.assertIs(deck.band_notes[0][1],y)
        b.history.append((270,[61],-1,1.))
        Backing._listen_to_bass(b,270)
        out=deck.band_notes[0][1]
        self.assertTrue(np.all(y==1.) and np.all(out[:271]==1.))
        self.assertLess(np.max(abs(np.diff(out))),.02)
        self.assertTrue(.2<out[-1]<.4)
        self.assertEqual(b.damped,1)
