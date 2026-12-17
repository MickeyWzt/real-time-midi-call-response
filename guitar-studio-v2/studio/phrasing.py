"""Bidirectional infilling and comparative scoring of whole prospective replies."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.special import log_softmax,softmax
from . import spans as model
from .language import ENERGY,DUR,TIMES

MODEL='duo_a'
def encode_context(events,intent,context,limit):
    # The current key may be a clean break. Never feed the old performance
    # as a seamless prefix in that case.
    history=[]
    if context.last and not intent.changed and not intent.support:
        for turn in context.turns[-2:]:
            history += [(turn.user,turn.feel.local),(turn.response,turn.feel.local)]
    history.append((events,intent.pulse))
    notes=[];bass=[];size=[];length=[];level=[];up=[];delta=[];roots=[];h=[];pulse=[]
    for seq,beat in history:
        for i,g in enumerate(seq):
            notes.append(max(g.notes));bass.append(min(g.notes));size.append(len(g.notes))
            length.append(g.duration/beat)
            level.append(g.gain)
            up.append(0 if g.up is None else (1 if g.up else -1))
            gap=(seq[i+1].t-g.t)/beat if i+1<len(seq) else max(.5,g.duration/beat+.2)
            delta.append(np.clip(gap,.125,4.))
            roots.append(g.root)
            p=np.zeros(12,'f')
            if g.root>=0:
                for v in g.notes:p[v%12]=1.
            h.append(p);pulse.append(beat)
    z=np.asarray(delta,'f')
    return model.features(notes,bass,size,np.cumsum(np.r_[0.,z[:-1]]),np.array(length),level,
                    up,pulse,h,roots,delta=z)[-limit:]

def encode_idea(row,beat):
    points=np.array([m.pitch for m in row])
    gap=np.array([m.gap for m in row])
    harmony=np.zeros((len(row),12),'f')
    for i,m in enumerate(row):
        harmony[i,list(m.harm.notes)]=1.
    return model.features(points,[min(p for _,p in m.voicing) if getattr(m,'voicing',()) else
                                    m.pitch-12 if m.stroke else m.pitch for m in row],
        [len(m.voicing) if getattr(m,'voicing',()) else 4 if m.stroke else 1 for m in row],[m.pos for m in row],
        gap*np.array([m.ring for m in row]),[m.level for m in row],
        [1 if m.up else -1 if m.stroke else 0 for m in row],beat,
        harmony,[m.harm.root for m in row],delta=gap)

def compare(rows,events,intent,context):
    # Jointly score the opening and the approach to the ending. Alternate
    # holes cover every attack once without exposing a token in its own input.
    longest=max(map(len,rows))
    prefix=encode_context(events,intent,context,min(20,model.T-longest))
    l=len(prefix)
    n=len(rows);t=l+longest
    a=np.zeros((n,t,25),'f')
    a[:,:l]=prefix
    valid=np.ones((n,t),bool)
    ref=np.full(n,int(np.median(prefix[:,0])),'i')
    for k,row in enumerate(rows):
        end=l+len(row)
        a[k,l:end]=encode_idea(row,intent.pulse)
        valid[k,end:]=False
        a[k,l:,3]+=prefix[-1,3]+model.GAPS[int(prefix[-1,4])]
    a[:,:,3]-=a[:,l:l+1,3].copy()
    a=np.tile(a,(2,1,1))
    j=np.arange(t)-l
    hide=(j[None,:]>=0)&((j[None,:]%2)==np.repeat(np.arange(2),n)[:,None])
    x=model.inputs(a,hide,np.zeros_like(hide),np.tile(ref,2))
    y=model.forward(x,model.weights(MODEL),np.tile(valid,(2,1)))
    y=np.where(hide[:n,:,None],y[:n],y[n:])[:,l:]
    logits=[log_softmax(z,axis=-1) for z in np.split(y,model.CUTS,axis=-1)]
    return logits,ref

def weave(rows,events,intent,context,lo,hi,seed,joint=None):
    logits,ref=compare(rows,events,intent,context)
    top,pc,width,gate,energy,timing,sweep,gap=logits
    strength=np.asarray(intent.key.weights)
    theme=intent.theme
    allnotes=np.arange(lo,hi+1)
    costs=[];strokes=[];new=[]
    for k,row in enumerate(rows):
        rng=np.random.default_rng([1326,context.count,k,int(seed)])
        res=[];value=0.;altered=0
        # Vary how much of the first draft is re-composed. Keep comparison
        # candidates that use only articulation from the second pass.
        expand=k%4!=0 and not intent.support and len(row)>2 and (joint is None or not joint[k])
        phase=k%2
        cents=np.clip(allnotes-ref[k]+model.SPAN,0,2*model.SPAN)
        names=(allnotes-ref[k])%12
        for j,m in enumerate(row):
            prev=res[-1].pitch if res else int(prefix_pitch(events,intent))
            target=row[j+1].pitch if j+1<len(row) else m.pitch
            pitch=m.pitch
            cadence=m.finish or j==len(row)-1
            anchored=(pitch==intent.pedal or cadence or m.stroke or (j==0 and k%3))
            if intent.pedal is not None and pitch-intent.pedal>=6:anchored=True
            joint=top[k,j,cents]*.84+pc[k,j,names]*.44
            if expand and not anchored and (j%2==phase or j==1 and len(row)==3):
                # Ask for a viable path into the next anchor. Stepwise notes
                # outside the vertical chord are candidates, not errors.
                inside=np.isin(allnotes%12,m.harm.notes)
                approach=(abs(allnotes-target)<=2)&(abs(allnotes-prev)<=3)
                fit=joint+strength[allnotes%12]*(1.65-approach*.62)
                fit+=inside*(.39+.83*m.weight)
                fit-=.101*abs(allnotes-pitch)+.056*abs(allnotes-target)
                fit-=.122*np.maximum(0.,abs(allnotes-prev)-4.)**1.40
                fit-=.090*np.maximum(0.,abs(allnotes-target)-4.)**1.46
                fit-=1.42*(allnotes==prev)+1.51*(allnotes==target)
                if intent.pedal is not None:fit+=1.04*(allnotes==intent.pedal)
                if j>0 and j<=len(theme.contour):
                    relation=np.sign(theme.contour[j-1])
                    fit+=.53*(np.sign(allnotes-prev)==relation*(1 if k%3 else -1))
                if j>=2:
                    fit-=.62*(allnotes==res[-2].pitch)
                    fit-=.64*((allnotes-prev)*(prev-res[-2].pitch)>0)*(abs(prev-res[-2].pitch)>4)
                # Exploration affects near alternatives only. Use separate
                # streams for the critic and the player's physical movement.
                wish=fit+np.clip(rng.gumbel(size=len(fit)),-2.,2.)*.46
                pitch=int(allnotes[np.argmax(np.where(fit>fit.max()-2.1,wish,-1.e5))])
                altered+=int(pitch!=m.pitch)
            if m.stroke:
                value+=.48*np.logaddexp.reduce(width[k,j,2:])
            else:
                q=min(len(allnotes)-1,max(0,pitch-lo))
                value+=.65*joint[q]+.25*width[k,j,0]
            # Energy, forward push and damping are conditional on *both*
            # neighbouring contacts. Preserve expressive rests and long ends.
            wt=softmax(energy[k,j]*1.24)
            level=float(wt@ENERGY)
            level=(.91*m.level+.09*level) if m.shaped else (.72*m.level+.28*level)
            direction=m.up
            if m.stroke and not cadence and j>0:
                logp=sweep[k,j]
                if abs(logp[1]-logp[0])>.71:direction=bool(logp[1]>logp[0])
                value+=.31*logp[int(direction)]
            ring=m.ring
            if not cadence and intent.detached<.4 and not m.shaped:
                ring=ring*.74+.26*float(softmax(gate[k,j]*1.13)@DUR)
            # This head predicts the next IOI residual. Integrate locally
            # and remove drift at the phrase level, not per-sample jitter.
            lag=float(softmax(timing[k,j]*1.23)@TIMES)
            res.append(replace(m,pitch=pitch,level=level,ring=ring,up=direction,
                               express=.53*m.express+.47*lag))
        if len(res)>2:
            expr=np.cumsum([0.]+[m.express for m in res[:-1]])
            expr-=np.linspace(0.,expr[-1],len(expr))
            res=[replace(m,express=float(np.clip(x,-.062,.062))) for m,x in zip(res,expr)]
        costs.append(value/len(row));strokes.append(altered);new.append(res)
    return new,np.array(costs),strokes

def prefix_pitch(events,intent):
    return intent.register if intent.strummed else max(events[-1].notes)
