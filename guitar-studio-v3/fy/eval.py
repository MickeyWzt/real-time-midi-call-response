"""Disjoint track evaluation with fixed self history. Not a live listening score."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .paths import MODELS,REPORTS
from .train import dataset,future
from .data import T,HELD
from .ear import HZ,BLOCK
from .model import Partner


def load(path=MODELS/'partner.pt'):
    torch.set_num_threads(1)
    model = Partner()
    path = Path(path)
    if path.suffix=='.npz' or (path == MODELS/'partner.pt' and not path.exists()):
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as weights:
            state = {k:torch.from_numpy(weights[k]) for k in weights.files}
    else:
        state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def precision(y,s):
    order = np.argsort(-s,kind='stable')
    ranks = np.flatnonzero(y[order]>.5)+1
    return float(np.mean(np.arange(1,len(ranks)+1)/ranks)) if len(ranks) else 0.


def role_change(model,x):
    # Construct two controlled changes. This is an intervention on recordings,
    # never interpreted as an observed human intention.
    part = 5*HZ
    if x.shape[2]<3*part:
        return []
    pair = torch.cat([x[:,:,:part],x[:,:,part:part*2].flip(1),x[:,:,part*2:3*part]],dim=2)
    role = model(pair)[1].sigmoid()[0].numpy()
    hits = []
    for pos in (part,part*2):
        for i in range(2):
            want = (pos==part)==(i==1)
            v = (role[i,pos:pos+part]>.5)==want
            good = np.flatnonzero(np.convolve(v.astype(int),np.ones(10),'valid')==10)
            hits.append(float(good[0]/HZ) if len(good) else 5.)
    return hits


@torch.inference_mode()
def report(split='dev',save=True):
    model = load()
    scores = {}
    for r,xx,yy in dataset(split):
        x,y = torch.from_numpy(xx[None]),torch.from_numpy(yy[None])
        truth = future(y)[0][0].numpy()[:,25:]
        masks = ('full','self_only','delayed')
        pred = {}
        for mode in masks:
            if mode=='full':
                z,role,heard,_ = model(x,stream=True)
                pred[mode] = z.sigmoid().numpy()[0,:,25:-10,:]
            else:
                altered = x.clone()
                altered[:,0]=0
                if mode=='delayed':
                    altered[:,0,40:]=x[:,0,:-40]
                rev = x.flip(1)
                other = rev.clone()
                other[:,0]=0
                if mode=='delayed':
                    other[:,0,40:]=rev[:,0,:-40]
                p = model(torch.cat([altered,other]),stream=True)[0]
                pred[mode] = p.sigmoid().numpy()[:,0,25:-10]
        row = dict(name=r['name'],kind=r['kind'],n=int(truth[:,:,0].size))
        fire = truth[:,:,0].ravel()
        row['prior'] = float(np.mean(fire))
        for mode,z in pred.items():
            p = z[:,:,0].ravel().clip(.00001,.99999)
            row[mode+'_ap'] = precision(fire,p)
            row[mode+'_bce'] = float(-np.mean(fire*np.log(p)+(1-fire)*np.log1p(-p)))
        if r['kind']=='gs':
            row['new_chart'] = r['name'][3:] in HELD
            pr = role.sigmoid()[0,:,HZ:].numpy()
            row['role'] = float(((pr[0]>.5).mean()+(pr[1]<.5).mean())*.5)
            q = heard.sigmoid()[0,:,25:-10].numpy()
            active = yy[:,25:-10,5:T]
            row['pitch_ap'] = precision(active.ravel(),q.ravel())
            row['switch_seconds'] = role_change(model,x)
            idx = truth[:,:,0]>.5
            hit = np.take_along_axis(truth[:,:,T:],pred['full'][:,:,5:].argmax(-1)[...,None],axis=-1)
            row['pc_hit'] = float(hit[idx].mean())
        scores[r['id']] = row
    stats = {}
    for kind in ('gs','duet','gs_new'):
        rows = [r for r in scores.values() if (r['kind']==kind or (kind=='gs_new' and r.get('new_chart')))]
        if not rows:
            continue
        s = {key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in
             ('name','kind','n','switch_seconds','new_chart')}
        gain = np.array([r['full_ap']-r['self_only_ap'] for r in rows])
        s['pairs'] = len(rows)
        s['ap_wins'] = int((gain>0).sum())
        if kind!='duet':
            delays = np.array([d for r in rows for d in r['switch_seconds']])
            s['switches'] = len(delays)
            s['switch2'] = float((delays<=2.).mean())
            s['switch_median_s'] = float(np.median(delays))
        stats[kind] = s
        print(kind,{k:round(v,4) for k,v in s.items()})
    doc = dict(split=split,mean_per_pair=stats,details=list(scores.values()))
    if save:
        (REPORTS/(split+'.json')).write_text(json.dumps(doc,indent=2),encoding='utf8')
    return doc


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['dev','test'],default='dev',nargs='?')
    report(parser.parse_args().split)
