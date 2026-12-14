"""File-injected tests for the complete turn gate and callback. No physical device opens."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from studio.engine import warmup
from studio.features import change_rate
from studio.live import Live, PhraseGate, StreamAnalysis, PendingReply, choose, answer_turn, ear
from studio.library import sample


def source(key,sr):
    x,s,*_=sample(key)
    return change_rate(x,s,sr)


class VirtualStream:
    def __init__(self,**kw):
        self.settings=kw
        self.active=False
        self.latency=(.005,.006)
        self.closed=False

    def start(self):
        self.active=True

    def abort(self):
        self.active=False

    def close(self):
        self.closed=True


DEVICES=[dict(index=11,kind='input',rates=[48000,44100],channels=2,host='Test',name='Guitar DI'),
         dict(index=16,kind='output',rates=[48000],channels=2,host='Test',name='Headphones')]


class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def test_buffer_independence(self):
        for sr in (44100,48000):
            raw=source('rapid',sr)
            data=np.r_[np.zeros(int(sr*.22),'f'),raw,np.zeros(sr,'f')]
            whole=PhraseGate(sr).feed(data)
            self.assertIsNotNone(whole)
            for block in (128,557,1024):
                gate=PhraseGate(sr)
                for i in range(0,len(data),block):
                    turn=gate.feed(data[i:i+block])
                    if turn:
                        break
                self.assertEqual(turn.reason,'pause')
                self.assertGreaterEqual(turn.quiet,.26)
                np.testing.assert_array_equal(turn.audio,whole.audio)
                np.testing.assert_array_equal(turn.prior,whole.prior)
                self.assertEqual(turn.firsts,whole.firsts)
            r=answer_turn(whole,sr)
            self.assertEqual([g.label for g in r.events],'C C G G Am Am F F'.split())
            self.assertEqual([g.up for g in r.events],[False,True]*4)

    def test_preview_is_causal_and_separate(self):
        x=source('eight-strokes',48000)
        a=StreamAnalysis(48000,-53.)
        for i in range(7,170,2):
            a.push(x[:i*480])
        old=a.features.copy()
        head=x[:170*480].copy()
        tail=np.random.default_rng(62).normal(0,.15,24000).astype('f')
        expect=ear().predict(np.r_[head,tail],48000)
        np.testing.assert_allclose(old,expect[:len(old)],atol=3.e-5,rtol=1.e-4)
        self.assertTrue(a.firsts)
        self.assertLess(a.firsts[0]['heard_s']-a.firsts[0]['estimated_contact_s'],.145)

    def test_manual_and_silent_gate(self):
        g=PhraseGate()
        self.assertIsNone(g.feed(np.zeros(49000,'f')))
        self.assertIsNone(g.finish())
        self.assertIsNone(g.feed(source('bend',48000)[:24000]))
        t=g.finish()
        self.assertEqual(t.reason,'manual')
        self.assertEqual(answer_turn(t,48000).events[0].notes,(76,))
        self.assertFalse(g.live)
        self.assertIsNone(g.finish())

    def test_new_attack_cancels_prepared_turn(self):
        # Start to respond during a rest. Another upstroke must invalidate it.
        sr=48000
        x=source('rapid',sr)
        g=PhraseGate(sr,pause_ms=420)
        with ThreadPoolExecutor(max_workers=1) as pool:
            plan=PendingReply(pool,sr,'answer',-48)
            self.assertIsNone(g.feed(np.r_[x[:round(.280*sr)],np.zeros(7200,'f')]))
            plan.prepare(g,0)
            self.assertIsNotNone(plan.job)
            pre_key=plan.key
            turn=g.feed(np.r_[x[round(.282*sr):],np.zeros(sr,'f')])
            self.assertIsNotNone(turn)
            self.assertNotEqual(turn.key(sr),pre_key)
            r=plan.finish(turn,0)
            self.assertFalse(r.prepared_during_rest)
            self.assertEqual([v.label for v in r.events],'C C G G Am Am F F'.split())

    def test_preparation_commits_only_at_pause(self):
        sr=48000
        raw=source('bend',sr)
        pcm=np.r_[np.zeros(9600,'f'),raw,np.zeros(sr,'f')]
        gate=PhraseGate(sr)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=PendingReply(pool,sr,'answer',-48)
            for i in range(0,len(pcm),480):
                turn=gate.feed(pcm[i:i+480])
                if turn is not None:
                    break
                pending.prepare(gate,0)
            r=pending.finish(turn,0)
        self.assertTrue(r.prepared_during_rest)
        self.assertEqual(r.stop_reason,'pause')
        self.assertEqual(len(r.audio),len(turn.audio))
        self.assertGreater(len(r.audio),r.analysis_frames)
        self.assertEqual(r.events[0].notes,(76,))

    def test_device_validation_and_lifecycle(self):
        self.assertEqual(choose(DEVICES,11,16),(48000,2,2))
        for options in ({'host':'Other'},{'rates':[96000]}):
            with self.assertRaises(ValueError):
                choose([DEVICES[0],{**DEVICES[1],**options}],11,16)
        live=Live()
        with patch('studio.live.devices',return_value=DEVICES),patch('sounddevice.Stream',VirtualStream):
            for i in range(2):
                live.start(dict(input=11,output=16,channel=1),lambda _:None)
                stream=live.stream
                self.assertTrue(stream.active)
                self.assertEqual(live.snapshot()['driver_ms'],[5.,6.])
                with self.assertRaises(ValueError):
                    live.start(dict(input=11,output=16),lambda _:None)
                live.stop()
                self.assertTrue(stream.closed)
                self.assertFalse(live.detector.recording.any())
                self.assertEqual(live.snapshot()['state'],'idle')

    def test_callback_mute_and_no_echo(self):
        live=Live()
        x=np.full((512,2),.4,'f')
        out=np.zeros_like(x)
        live.status='responding'
        live.output=np.full(1536,.25,'f')
        live._callback(x,out,len(x),None,None)
        self.assertTrue(np.all(out==.25))
        live.set_gain(0.)
        live._callback(x,out,len(x),None,None)
        self.assertAlmostEqual(float(out[0,0]),.25)
        self.assertEqual(out[-1,1],0.)
        live._callback(x,out,len(x),None,None)
        self.assertFalse(out.any())
        self.assertEqual(live.status,'settling')
        self.assertTrue(live.events.empty())
        live._callback(x,out,len(x),None,None)
        self.assertTrue(live.events.empty())
        with self.assertRaises(ValueError):
            live.set_gain(float('nan'))
        live.stop()
