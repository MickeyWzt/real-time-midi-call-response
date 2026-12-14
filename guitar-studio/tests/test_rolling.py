"""Reuse is allowed to save time, never to change a decision or waveform."""
from __future__ import annotations

import unittest
import numpy as np

from studio.engine import ROOT, warmup
from studio.features import change_rate
from studio.library import sample, catalog
from studio.live import Turn,answer_turn,prepare_prefix,ear


def exercise(name,sr,replace_by=None):
    x,rate,*_=sample(name)
    hop=sr//100
    y=change_rate(x,rate,sr)
    audio=y[:len(y)//hop*hop]
    prob=ear().predict(audio,sr)
    cache=None
    for n in range(100,len(audio)//hop-4,68):
        cache=prepare_prefix(audio[:n*hop],sr,prob[:n-10],-53.,cache)
    if replace_by:
        x,rate,*_=sample(replace_by)
        z=change_rate(x,rate,sr)
        audio=z[:len(z)//hop*hop]
        prob=ear().predict(audio,sr)
    turn=Turn(audio,prob,[],0.,'manual')
    a=answer_turn(turn,sr,gate_db=-53.)
    b=answer_turn(turn,sr,gate_db=-53.,prefix=cache)
    if a.events!=b.events or a.routes!=b.routes or a.plan.gestures!=b.plan.gestures:
        raise AssertionError((name,sr,'Different detected or planned gestures'))
    np.testing.assert_array_equal(a.reply,b.reply)
    return dict(example=name,rate=sr,original_ms=round(a.milliseconds['total'],3),
                remaining_ms=round(b.milliseconds['total'],3),reuse=b.analysis_reuse,
                samples=len(a.reply),identical=True)


class Rolling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warmup()

    def test_same_audio_and_gestures(self):
        for sr in (44100,48000):
            for name in ('rapid','groove','fingerstyle'):
                with self.subTest(name=name,rate=sr):
                    row=exercise(name,sr)
                    self.assertGreater(row['reuse']['feature_frames'],80)
                    self.assertGreater(row['reuse']['voicings'],0)
                    if name=='fingerstyle':
                        self.assertGreater(row['reuse']['curves'],0)

    def test_changed_audio_cannot_borrow_measurements(self):
        stats=exercise('rapid',48000,'eight-strokes')['reuse']
        self.assertEqual(stats,dict(feature_frames=0,voicings=0,curves=0))


if __name__=='__main__':
    import json
    warmup()
    reports=[]
    for rate in (44100,48000):
        for item in catalog():
            row=exercise(item['id'],rate)
            reports.append(row)
            print(row,flush=True)
    path=ROOT/'reports/rolling.json'
    path.write_text(json.dumps(reports,indent=2),encoding='utf-8')
