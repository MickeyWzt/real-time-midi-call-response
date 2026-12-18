"""An original short study for comparing the instruments with a fixed performance."""
from dataclasses import asdict
import json
import numpy as np
from .instrument import OPEN, SR, Pluck, play, room, match, save
from .paths import LISTEN, REPORTS


def study():
    notes = []
    beat = 60/92
    def pick(b, s, fret, v, hold, bend=()):
        notes.append(Pluck(.12+beat*b,s,OPEN[s]+fret,v,hold*beat,bend))
    def brush(b, shape, v, hold, spread, up=False):
        grip = [(s,int(f)) for s,f in enumerate(shape) if f!='x']
        if up:
            grip.reverse()
        for j,(s,fret) in enumerate(grip):
            dt = spread*(j/(len(grip)-1))**1.1
            pick(b+dt/beat,s,fret,v*(1-.072*j),hold-dt/beat)
    # Em9  | Cmaj7 | G  | D - B7 | Em  | Cmaj7 - B7 | Em9
    for b,s,f,v,h in [
        (0,0,0,.78,3.93),(.49,2,2,.45,3.18),(1.01,3,0,.51,2.81),(1.52,4,0,.55,2.3),
        (1.99,5,2,.72,1.02),(3.03,5,3,.73,.45),(3.52,5,0,.52,1.32),
        (4,1,3,.73,3.89),(4.52,2,2,.48,3.16),(4.98,3,0,.47,2.82),
        (5.47,4,0,.57,1.33),(5.99,5,0,.70,.85),(6.96,4,3,.60,.38),(7.48,4,0,.51,1.04)]:
        pick(b,s,f,v,h)
    brush(8,'320003',.68,1.75,.071)
    for b,v in [(9.97,.73),(10.47,.40),(10.97,.59)]:
        pick(b,5,3,v,.41)
    pick(11.48,5,5,.72,.51)
    brush(12,'xx0232',.72,1.26,.044)
    brush(13.48,'xxx232',.48,.27,.021,True)
    brush(14,'x21202',.69,1.81,.061)
    brush(15.52,'xxx202',.47,.35,.024,True)
    brush(16,'022000',.83,1.35,.066)
    brush(17.5,'xxx000',.46,.38,.024,True)
    brush(18,'x22000',.64,.21,.039)
    brush(19,'xx2000',.58,.77,.031)
    brush(20,'x32000',.75,1.85,.054)
    pick(21.51,4,3,.56,.43)
    brush(22,'x21202',.68,.81,.045)
    pick(23,4,4,.65,.97,((0,0),(.35,0),(.5,.10),(.58,0)))
    brush(24,'024030',.68,4.2,.19)
    return notes


def main():
    names = ['steel','archtop','nylon']
    notes = study()
    waves = match([room(play(notes,name)) for name in names])
    results = []
    for k,(name,y) in enumerate(zip(names,waves),1):
        results.append(dict(instrument=name,**save(LISTEN/f'guitar-{k}.wav',y)))
    head = round(4*60/92*SR)
    gap = np.zeros((int(.54*SR),2),'f')
    clips = []
    for start, end in [(0,2*head),(3*head,5*head)]:
        for y in waves:
            a = y[start:end].copy()
            a[:700] *= np.linspace(0,1,700)[:,None]
            a[-4000:] *= np.linspace(1,0,4000)[:,None]
            clips.extend([a,gap])
    quick = save(LISTEN/'01-guitars.wav', np.concatenate(clips))
    data = dict(instruments=results,short=quick,notes=[asdict(n) for n in notes])
    (REPORTS/'audition.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(results, quick, len(notes))


if __name__=='__main__':
    main()
