"""One pluck per string. Absolute sample positions, independent ring and choke."""
from dataclasses import dataclass
from functools import lru_cache
import json
import io
import zipfile
import numpy as np
from scipy import signal
import soundfile as sf
from .paths import ASSETS, REPORTS
from .bank import NATIVE

SR = 48000
OPEN = (40, 45, 50, 55, 59, 64)


@dataclass(frozen=True)
class Pluck:
    time: float
    string: int
    pitch: int
    velocity: float
    hold: float
    bend: tuple = ()  # (seconds, semitones), measured from initial contact

    def __post_init__(self):
        if not (0 <= self.string < 6 and 0 <= self.pitch-OPEN[self.string] <= 20
                and self.time >= 0 and 0 < self.velocity <= 1 and self.hold > 0):
            raise ValueError(self)


class Archtop:
    def __init__(self):
        self.data = np.load(ASSETS/'archtop.npz', allow_pickle=False)
        rows = json.loads((REPORTS/'samples.json').read_text(encoding='utf8'))['records']
        self.info = {tuple(r['key']): r for r in rows if r['mode']=='one'}
        self.roots = sorted({p for p, l, r in self.info})

    def source(self, n, rr):
        root = min(self.roots, key=lambda k: abs(k-n.pitch))
        layer = int(np.searchsorted([.34, .58, .82], n.velocity))
        key = root, layer, rr % 4
        meta = self.info[key]
        y = self.data[f'one_{root}_{layer}_{rr%4}']
        release = self.data[f'release_{root}_0_{rr%5}']
        # Keep some original body resonances, correct only most of the tuning drift.
        gain = .097 / (meta['energy']**.82 * .081**.18)
        return y, NATIVE, root+.007*meta['cents'], gain, release


class MetaGuitar:
    """Read original V2 source banks directly, without V2 modeling or its effects."""
    def __init__(self, family):
        source = ASSETS/f'{family}.guitar'
        self.z = zipfile.ZipFile(source)
        self.info = {tuple(map(int,k.split('-'))):v for k,v in json.loads(self.z.read('index.json')).items()
                     if abs(v['cents'])<45 and v['rms']>.025}
        self.cache = {}

    def sample(self,s,p,l):
        if (s,p,l) in self.cache:
            return self.cache[s,p,l]
        y,sr = sf.read(io.BytesIO(self.z.read(f'{s}-{p}-{l}.flac')), dtype='float32')
        level = np.sqrt(np.mean(y[:round(.23*sr)]**2))
        self.cache[s,p,l] = y, sr, p+.007*self.info[s,p,l]['cents'], .097/(level**.82*.26**.18), None
        return self.cache[s,p,l]

    def source(self, n, rr):
        layer = int(np.searchsorted([.49,.78], n.velocity))
        key = n.string,n.pitch,layer
        if key not in self.info:
            key = min(self.info, key=lambda k: 40*abs(k[1]-n.pitch)+5*abs(k[0]-n.string)+abs(k[2]-layer))
        return self.sample(*key)


@lru_cache(maxsize=1)
def get_bank(name):
    if name=='archtop':
        return Archtop()
    if name not in ('nylon','steel'):
        raise ValueError(name)
    return MetaGuitar(name)


def preload(bank):
    """Resolve every on-stage sample before entering the audio callback."""
    if isinstance(bank, Archtop):
        if isinstance(bank.data,np.lib.npyio.NpzFile):
            with bank.data as data:
                bank.data = {k:data[k] for k in data.files}
    else:
        # The decoder never goes above fret 13. Resolve fallback samples too.
        for s,base in enumerate(OPEN):
            for fret in range(14):
                for velocity in (.36,.62,.86):
                    bank.source(Pluck(0,s,base+fret,velocity,.2),0)


def voice(bank, note, rr):
    wave, rate, center, norm, release = bank.source(note, rr)
    speed = rate/SR * 2**((note.pitch-center)/12)
    length = round(note.hold*SR)
    tail = round(SR * (.078 if note.hold < .15 else .162))
    pos = np.arange(length+tail, dtype='f')
    if note.bend:
        t, semi = zip(*note.bend)
        pos = np.cumsum(speed*2**(np.interp(pos/SR,t,semi)/12))
    else:
        pos *= speed
    i = np.minimum(pos.astype('i'),len(wave)-2)
    y = wave[i] + (wave[i+1]-wave[i])*np.minimum(1.,pos-i)
    y *= norm*note.velocity
    y[length:] *= np.cos(np.linspace(0, np.pi/2,tail))**3
    if release is not None:
        # Use the recorded release quietly, without retriggering the pluck.
        j = np.arange(tail)*speed
        k = np.minimum(j.astype('i'),len(release)-1)
        y[length:] += release[k]*.25*note.velocity*np.exp(-note.hold)*np.linspace(1,0,tail)
    y[:32] *= np.linspace(0,1,32)
    return y.astype('f')


class Strings:
    def __init__(self, name='nylon'):
        self.bank = get_bank(name)
        self.rr = {}
        self.voices = {}
        self.cursor = 0

    def add(self, n):
        at = round(n.time*SR)
        if at < self.cursor:
            raise ValueError('late contact')
        prev = self.voices.get(n.string)
        rr = self.rr.get(n.pitch, 0)
        self.rr[n.pitch] = rr + 1
        y = voice(self.bank, n, rr)
        if prev is not None:
            start, old = prev
            if at < start:
                raise ValueError('out-of-order pluck')
            if at < start+len(old):
                cross = min(round(.015*SR), len(y), len(old)-(at-start))
                y[:cross] += old[at-start:at-start+cross]*np.linspace(1,0,cross)
            # A future pluck cannot erase any still unplayed samples.
            if at > self.cursor:
                prefix = np.zeros(at-self.cursor, 'f')
                i, j = max(self.cursor,start), min(at,start+len(old))
                if j>i:
                    prefix[i-self.cursor:j-self.cursor] = old[i-start:j-start]
                y = np.concatenate([prefix,y])
                at = self.cursor
        self.voices[n.string] = at, y

    def block(self, frames):
        out = np.zeros(frames, 'f')
        stop = self.cursor+frames
        for string, (start, y) in list(self.voices.items()):
            i, j = max(start,self.cursor), min(stop,start+len(y))
            if j>i:
                out[i-self.cursor:j-self.cursor] += y[i-start:j-start]
            if start+len(y)<=stop:
                del self.voices[string]
        self.cursor = stop
        return out


def play(notes, name='nylon'):
    engine = Strings(name)
    notes = sorted(notes,key=lambda n:n.time)
    blocks = []
    for n in notes:
        at = round(n.time*SR)
        if at>engine.cursor:
            blocks.append(engine.block(at-engine.cursor))
        engine.add(n)
    end = max((n.time+n.hold for n in notes),default=0)+.55
    blocks.append(engine.block(round(end*SR)-engine.cursor))
    return np.concatenate(blocks)


def dual_mono(x):
    """Copy a single mix to both outputs. Fold any existing L/R mix equally."""
    x = np.asarray(x)
    if x.ndim == 2 and x.shape[1] == 2:
        x = x.mean(axis=1)
    if x.ndim != 1:
        raise ValueError("Expected mono audio or a stereo pair")
    return np.column_stack((x, x))


def room(x):
    """Use the average of both original room responses for a centered reverb."""
    responses = []
    for side in (0,1):
        rng = np.random.default_rng(129+side)
        t = np.arange(int(SR*.55))/SR
        ir = signal.sosfilt(signal.butter(2,4900,fs=SR,output='sos'), rng.normal(size=len(t)))
        ir *= (t>.018)*np.exp(-13*t)
        ir *= .118/np.linalg.norm(ir)
        ir[np.array([431,715,1021])+side*np.array([78,-115,175])] += [.082,-.051,.037]
        ir[0] = 1.
        responses.append(ir)
    ir = np.mean(responses,axis=0).astype('f')
    return dual_mono(signal.oaconvolve(x,ir)[:len(x)])


def loudness(y):
    """Integrated K-weighted loudness for mono/stereo PCM at 48 kHz."""
    sos = [[1.53512485958697,-2.69169618940638,1.19839281085285,1,-1.69065929318241,.73248077421585],
           [1,-2,1,1,-1.99004745483398,.99007225036621]]
    x = signal.sosfilt(sos, y, axis=0)
    p = x*x if x.ndim==1 else (x*x).sum(1)
    m = SR//10
    e = p[:len(p)//m*m].reshape(-1,m).mean(1)
    if len(e)<4:
        raise ValueError("clip under 400 ms")
    e = np.convolve(e,np.ones(4)*.25,'valid')
    e = e[e>10**((-70+.691)/10)]
    if not e.size:
        raise ValueError("silent clip")
    return float(-.691+10*np.log10(e[e>=.1*e.mean()].mean()))


def match(waves, target=-18):
    levels = [loudness(x) for x in waves]
    target = min(target, *(l+20*np.log10(.81/abs(x).max()) for l,x in zip(levels,waves)))
    return [x*10**((target-l)/20) for l,x in zip(levels,waves)]


def save(path,y):
    if y.ndim!=2 or y.shape[1]!=2 or not np.array_equal(y[:,0],y[:,1]):
        raise ValueError("Expected identical left and right channels")
    if not np.isfinite(y).all() or abs(y).max()>=1:
        raise ValueError("bad PCM")
    sf.write(path,y,SR,subtype='PCM_16')
    z, rate = sf.read(path,dtype='float32')
    assert z.shape==y.shape and rate==SR
    return dict(file=path.name, seconds=round(len(z)/rate,3), lufs=round(loudness(z),3),
                peak_db=round(float(20*np.log10(abs(z).max())),2))
