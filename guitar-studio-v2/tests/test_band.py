import io,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from studio.engine import ROOT
from studio.session import Studio
from studio.musicbook import MusicBook
from studio.drums import Rhythm,Drums
from studio.backing import harmony,voicing
from studio.exchange import Exchange,Controls
from studio.transport import Deck
from studio.strings import TUNING

def replay(x,rate,style='straight',enabled=True,bpm=120,record=True,monitor='headphones',book=None):
    deck=Deck(rate,gain=.6)
    deck.drums=Drums(Rhythm(style,bpm,enabled,.4),rate)
    exchange=Exchange(deck,Controls(policy='together',record=record,monitor=monitor),None,None,book=book)
    y=np.zeros((len(x),2),'f')
    i=0
    while i<len(x):
        b=(251,512,447,283,576)[(i//400)%5]
        z=x[i:i+b,None]
        deck.callback(z,y[i:i+b],len(z))
        exchange.process(*deck.events.get_nowait())
        i+=b
    return exchange,y[:,0]

def melody(s):
    t=np.arange(s*2)/s
    return (.12*np.sin(2*np.pi*330*t)*np.exp(-4*(t%.25))).astype('f')

class BandTest(unittest.TestCase):
    def test_block_edges_and_long_clock(self):
        for s in (44100,48000):
            for name in ('straight','funk','bossa','waltz','shuffle','click'):
                d=Drums(Rhythm(name,137,True,.7),s)
                i=round(d.period*14000)-310
                a=np.zeros((1200,2),'f')
                b=a.copy()
                d.mix(i,a)
                d.mix(i,b[:321]);d.mix(i+321,b[321:])
                self.assertTrue(np.array_equal(a,b))
                self.assertGreater(abs(a).max(),.04)
                self.assertLess(abs(d.audio).max(),1.)
        self.assertRaises(ValueError,Rhythm,'swing',0,True)
        self.assertRaises(ValueError,Rhythm,'click',30,True)
        self.assertRaises(ValueError,Rhythm,'bossa',130,True,1.1)

    def test_reacts_while_sounding_and_rests(self):
        for sr in (44100,48000):
            for enabled in (False,True):
                x=np.r_[melody(sr),np.zeros(sr*2,'f')]
                e,y=replay(x,sr,enabled=enabled)
                self.assertEqual(e.submitted,0)
                self.assertGreaterEqual(e.band.hits,3)
                self.assertLess(e.band.stroke_log[0][0],sr*.9)
                self.assertTrue(all(at<2.22*sr for at,_,_ in e.band.stroke_log))
                drums=np.zeros((len(y),1),'f')
                e.deck.drums.mix(0,drums)
                backing=y-drums[:,0]
                self.assertGreater(abs(backing[:sr]).max(),.02)
                self.assertLess(abs(backing[-sr:]).max(),1e-6)
                tape=np.concatenate(list(e.tape.chunks()))
                self.assertLess(abs(tape[:,0]/32767-x).max(),.00004)
                self.assertLess(abs(tape[:,1]/32767-y).max(),.00004)
                self.assertEqual(e.gap_count,0)
                if enabled:
                    for at,_,_ in e.band.stroke_log:self.assertEqual(at%(sr//4),0)

    def test_no_spontaneous_guitar_with_drums(self):
        s=48000
        e,y=replay(np.zeros(s*2,'f'),s)
        self.assertGreater(abs(y).max(),.05)
        self.assertEqual(e.band.hits,0)
        room=np.r_[np.zeros(2400,'f'),.18*y[:-2400]]
        e,y=replay(room,s,monitor='speakers')
        self.assertEqual(e.band.hits,0)
        self.assertGreater(e.activity.leakage.matches,0)

    def test_harmony_changes_and_grips(self):
        for root in range(12):
            for third in (3,4):
                notes=(48+root,48+root+third,55+root)
                self.assertEqual(harmony([(0,notes,root,1.)],10,10),(root,third))
                for high in (0,1):
                    for lead in (49,70,88):
                        grip,_=voicing(root,third,high,45,lead)
                        self.assertTrue(all((n-root)%12 in (0,third,7) for _,n in grip))
                        self.assertTrue(all(0<=n-TUNING[k]<=20 for k,n in grip))
                        frets=[n-TUNING[k] for k,n in grip if n>TUNING[k]]
                        if frets:self.assertLessEqual(max(frets)-min(frets),4)

class MusicBookTest(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.st=Studio(self.t.name)
        self.addCleanup(self.st.book.flush)
        self.buf=(ROOT/'examples/rapid/input.wav').read_bytes()
    def edit(self,action,**fields):
        return self.st.command('/api/book',dict(action=action,**fields))['book']
    def make(self,who='One',g='Blue'):
        return self.edit('create',player=who,guitar=g)['rig']['id']
    def test_private_by_default_persistent_reversible(self):
        self.st.command('/api/sample',dict(id='rapid'))
        self.assertFalse(self.st.book.path.exists())
        k=self.make()
        self.st.command('/api/upload',{},self.buf)
        self.assertEqual(self.st.book.listing()['items'],[])
        self.edit('settings',rig=k,learning=True,imports=True,keep=True,matching=True)
        r=self.st.command('/api/upload',{},self.buf)
        self.assertEqual(r['book']['stats']['phrases'],1)
        self.assertEqual(r['book']['stats']['matched'],1)
        row=self.st.book.listing()['items'][0]
        x,s,_=self.st.book.read(k,row['id'])
        original=sf.read(io.BytesIO(self.buf),dtype='float32')[0]
        self.assertTrue(np.allclose(x,original,atol=4.e-5))
        self.st.command('/api/vary',dict(rev=r['revision'],seed=2))
        result=self.st.command('/api/revisit',dict(rig=k,item=row['id']))
        self.assertEqual(result['search']['personal_touch']['phrases'],1)
        self.assertEqual(len(self.st.book.listing()['items']),1)
        self.st.command('/api/sample',dict(id='bend'))
        self.assertEqual(len(self.st.book.listing()['items']),1)
        self.make(g='Red')
        self.assertFalse(self.st.describe()['loaded'])
        self.assertEqual(self.st.book.summary()['stats']['phrases'],1)
        self.assertEqual(self.st.book.summary()['stats']['matched'],0)
        self.make('Two')
        self.assertEqual(self.st.book.summary()['stats']['phrases'],0)
        self.assertRaises(ValueError,self.st.book.read,k,row['id'])
        self.st=Studio(self.t.name)
        self.assertIsNone(self.st.book.memory)
        self.assertEqual(self.edit('select',rig=k)['stats']['matched'],1)
        self.assertEqual(self.edit('forget',rig=k)['stats']['matched'],0)
        self.assertEqual(self.st.book.summary()['stats']['phrases'],1)
        self.edit('erase',rig=k,item=row['id'])
        self.assertEqual(self.st.book.summary()['stats']['phrases'],0)
        self.assertEqual(self.st.book.listing()['used'],0)
        self.edit('delete',rig=k)
        self.assertEqual(len(self.st.book.listing()['rigs']),2)

    def test_limit_pause_and_rejection(self):
        k=self.make()
        self.st.book.limit=16
        self.edit('settings',rig=k,learning=True,imports=True,keep=True)
        self.st.command('/api/upload',{},self.buf)
        b=self.st.book.listing()
        self.assertEqual(b['used'],0)
        self.assertIn('已满',b['note'])
        self.edit('settings',rig=k,learning=False,imports=True,keep=True)
        self.st.command('/api/upload',{},self.buf)
        self.assertEqual(len(self.st.book.listing()['items']),1)
        self.assertRaises(ValueError,self.make)
        self.assertRaises(ValueError,self.make,' ')

    def test_live_segment_and_end(self):
        k=self.make()
        e,_=replay(melody(48000),48000,book=self.st.book)
        e.finish_capture();e.finish_capture()
        self.st.book.flush()
        items=self.st.book.listing()['items']
        self.assertEqual(len(items),1)
        x,sr,_=self.st.book.read(k,items[0]['id'])
        self.assertLess(abs(x-melody(sr)).max(),.00004)
