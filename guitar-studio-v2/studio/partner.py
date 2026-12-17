"""Conditional guitar phrase model.

Predict a distribution over the entire pitch route, given a heard prefix
and a proposed timing trajectory. Potentials at each position can inspect
the full rhythm. Pairwise motion couples neighbouring pitches. Forward /
backward inference can therefore take a future cadence or a displaced
accent into account *before* playing the first note.
"""
from __future__ import annotations
import numpy as np
from scipy.special import softmax,log_softmax,logsumexp
from . import spans

MODEL='partner_1'
H=22
F=26
WIDTH=128
R=20
K=2*R+1
J=16
U=np.arange(-R,R+1)
D=U[None,:]-U[:,None]
DS=np.clip(D,-J,J)+J
LINK=(U[:,None]%12)*12+U[None,:]%12
HEADS=('pitch','degree','step','link','width','gate','gain')
SIZES=(K,12,J*2+1,144,4,6,5)
CUT=np.cumsum(SIZES)[:-1]
GATES=np.array([.23,.48,.72,.93,1.17,1.82])
GAINS=np.array([.49,.79,1.,1.21,1.59])

def inputs(z,mask,center_shift=0.,*,anchor=None):
    # z = upper pitch, lower pitch, string count, seconds to next
    # contact, release/gap ratio, force. Future rhythm is the *only*
    # musical information admitted after the boundary.
    n,t,_=z.shape
    i,j=np.ogrid[:n,:t]
    seen=mask&(j<H)
    after=mask&(j>=H)
    top=z[:,:,0].astype('i')
    bass=z[:,:,1].astype('i')
    size=z[:,:,2].astype('i')
    gap=np.clip(z[:,:,3],.047,3.5).copy()
    w=seen*(1.+.64*(j>=H-8))
    ref=np.rint((w*top).sum(1)/np.maximum(1.,w.sum(1))+center_shift).astype('i')[:,None]
    if anchor is not None:ref=np.asarray(anchor,dtype='i')[:,None]
    centered=top-ref
    # A real call doesn't tell us when an unplayed future begins.
    # Reconstruct that unknown gap from prior contacts on both paths.
    past=seen&(j!=H-1)
    norm=np.exp((np.log(gap)*past).sum(1)/np.maximum(1.,past.sum(1)))
    norm=np.where(past.any(1),norm,.287)
    gap[:,H-1]=norm
    loggap=np.log2(gap/norm[:,None])
    times=np.cumsum(np.where(mask,gap,0.),axis=1)-gap
    times-=times[:,H:H+1].copy()
    x=np.zeros((n,t,WIDTH),'f')
    x[i,j,np.clip(centered+R,0,K-1)]=seen
    x[i,j,41+centered%12]=seen
    x[i,j,53+(bass-ref)%12]=seen&(size>=2)
    step=top-np.roll(top,1,1)
    previous=np.roll(seen,1,1)&(j>0)
    x[i,j,65+step.clip(-12,12)+12]=previous&seen
    x[i,j,90+(size-1).clip(0,3)]=seen
    x[:,:,94]=np.clip(centered*.091,-2.,2.)*seen
    x[:,:,95]=np.clip((top-bass)*.0625,.0,2.)*seen
    x[:,:,96]=np.clip(np.log(z[:,:,4].clip(.085,2.4)),-1.74,.84)*seen
    x[:,:,97]=np.log(z[:,:,5].clip(.1,2.))*seen
    x[:,:,98]=seen;x[:,:,99]=after
    x[:,:,100]=np.clip((ref-59.)/14.,-1.75,1.75)
    x[:,:,101]=np.log2(norm[:,None]/.28)
    x[:,:,102]=np.clip(loggap,-2.5,2.5)
    x[:,:,103]=np.clip(np.log2(gap/.28),-2.4,2.6)
    x[:,:,104]=np.clip(loggap-np.roll(loggap,1,1),-1.9,1.9)*np.roll(mask,1,1)*(j>0)
    x[:,:,105]=(j-H)/16.
    x[:,:,106]=np.clip(times/4.,-2.,2.)
    x[:,:,107]=(j==H)
    x[:,:,108]=(j==H-1)
    count=after.sum(1,keepdims=True)
    x[:,:,109]=(j==H+count-1)
    x[:,:,110]=np.clip((j-H)/np.maximum(count-1,1),-.8,1.)
    x[:,:,111]=(count-14.)/12.
    rates=np.array([1.,.5,.25,.125])
    phase=2*np.pi*times[:,:,None]/norm[:,None,None]*rates
    x[:,:,112:116]=np.cos(phase)
    x[:,:,116:120]=np.sin(phase)
    x[:,:,120]=np.where(loggap<-.44,1.,.0)
    x[:,:,121]=np.where(loggap>.55,1.,.0)
    x[:,:,122]=np.where(gap<.125,1.,.0)
    x[:,:,123]=np.where(gap>.53,1.,.0)
    x[:,:,124:128]=np.sin((j-H)[:,:,None]*np.array([.31,.63,1.57,2.47]))
    return x*mask[:,:,None],ref[:,0]

def factors(raw):
    h=dict(zip(HEADS,np.split(raw,CUT,axis=-1)))
    unary=h['pitch']+h['degree'][...,U%12]
    pair=h['step'][...,DS]+h['link'][...,LINK]
    pair=pair-np.float32(.61)*np.maximum(abs(D)-J,0).astype('f')
    return unary,pair,h

def forward(scores,first,valid):
    """Normalized sum-product scan. Returns history and log Z per phrase."""
    n,t,k,_=scores.shape
    base=np.arange(n)
    state=np.full((n,k),-1.e4,'f')
    state[base,first]=0.
    history=[]
    total=np.zeros(n)
    for j in range(t):
        a=logsumexp(scores[:,j]+state[:,:,None],axis=1)
        b=logsumexp(a,axis=1)
        state=np.where(valid[:,j,None],a-b[:,None],state)
        total+=b*valid[:,j]
        history.append(state)
    return np.stack(history,axis=1),total

def sample_routes(scores,first,valid,rng,count):
    """Several independent routes from one normalized forward pass."""
    n,t,k,_=scores.shape
    batch=np.arange(n)
    hist,log_z=forward(scores,first,valid)
    result=np.zeros((count,n,t),'i')
    future=np.zeros((count,n,k),'f')
    for j in range(t-1,-1,-1):
        proposal=hist[:,j]+future
        pitch=np.argmax(proposal+rng.gumbel(size=(count,n,k)),axis=-1)
        result[:,:,j]=pitch
        future=np.where(valid[None,:,j,None],scores[batch,j,:,pitch],.0)
    return result,log_z

def draw(scores,first,valid,rng):
    """Backward sampling after exact normalization, no motif lookup."""
    paths,z=sample_routes(scores,first,valid,rng,1)
    return paths[0],z


def energy(scores,pitch,first,valid):
    n,t=pitch.shape
    prev=np.column_stack([first,pitch[:,:-1]])
    return np.sum(scores[np.arange(n)[:,None],np.arange(t),prev,pitch]*valid,axis=1)


def cues(events,intent,context):
    streams=[]
    if context.last and not intent.changed and not intent.support and len(events)<H:
        for previous in context.turns[-2:]:
            if previous.key.tonic==intent.key.tonic or previous.key.confidence<.53:
                streams+=list(filter(bool,[previous.user,previous.response]))
    streams.append(events)
    past=[]
    for seq in streams:
        for i,g in enumerate(seq):
            gap=(seq[i+1].t-g.t) if i+1<len(seq) else max(g.duration,intent.pulse*.72)
            past.append((max(g.notes),min(g.notes),len(g.strings),gap,
                         g.duration/max(.047,gap),g.gain))
    return past[-H:]

def prepare(answers,past,beat,*,plan=False):
    n=len(answers)
    t=max(len(row) for row in answers)
    if t>F:raise ValueError('phrase span')
    z=np.ones((n,H+t,6),'f')
    v=np.zeros((n,H+t),bool)
    v[:,H-len(past):H]=True
    z[:,H-len(past):H,:]=past
    for i,row in enumerate(answers):
        v[i,H:H+len(row)]=True
        z[i,H:H+len(row),3]=[m.gap*beat for m in row]
    x,ref=inputs(z,v)
    raw=spans.forward(x,spans.weights(MODEL),v)[:,H:]
    unary,pair,heads=factors(raw)
    prev=(z[:,H-1,0].astype(int)-ref+R).clip(0,K-1)
    result=unary,pair,heads,v[:,H:],ref,prev
    return result+(z,v) if plan else result

def backward(scores,valid):
    """Value of future choices for each possible current pitch."""
    n,t,k,_=scores.shape
    suffix=np.zeros((n,t,k),'f')
    for j in range(t-1,0,-1):
        val=logsumexp(scores[:,j]+suffix[:,j,None,:],axis=-1)
        val-=val.max(1,keepdims=True)
        suffix[:,j-1]=np.where(valid[:,j,None],val,0.)
    return suffix

def continue_lines(z,v,ref,scores,source,rng,count=2):
    """Guide the causal player by the change in backward values induced
    by a cadential, rhythmic or fingering goal. Never give it future pitch.
    """
    from . import continuum
    x,pitch,_=continuum.inputs(z,v,reference=ref)
    valid=v[:,H:]
    later=backward(scores,valid)
    prior=backward(source,valid)
    ix=np.tile(np.arange(len(v)),count)
    influence=np.repeat(np.linspace(.68,1.,count,dtype='f'),len(v))[:,None]
    def condition(t,prev,ll):
        q=log_softmax(scores[ix,t,prev]+later[ix,t],axis=-1)
        old=log_softmax(source[ix,t,prev]+prior[ix,t],axis=-1)
        odds=ll+.24*(old-ll).clip(-5.,5.)+influence*(q-old).clip(-5.5,4.0)
        return np.where(q<-1000.,-1.e4,odds)
    candidates,logp,attention=continuum.write(x[ix],pitch[ix],v[ix],spans.weights(continuum.MODEL),
                                     rng,adjust=condition,temperature=1.035)
    return candidates.reshape(count,len(v),-1)

def stasis(notes):
    """Fraction of the phrase spent circulating inside one two-note cell.

    A pedal alternating with a developing line (A B A C A D) has no cost.
    A rhythmic ostinato in the call licenses one in the answer.
    """
    if len(notes)<5:return 0.
    same=all_same=0
    for i in range(len(notes)-4):
        group=notes[i:i+5]
        if len(set(group))<=2:
            same+=1
            all_same+=int(len(set(group))==1)
    return (same+.5*all_same)/max(2,len(notes)-4)

def copies(pitches,orig):
    if len(pitches)<4 or len(orig)<4:return False
    # Exclude an exact replay, transposition or crop of the entire line.
    # Re-use at the scale of an inner motif remains available.
    a=np.diff(pitches).tolist()
    b=np.diff(orig).tolist()
    if len(a)>len(b):return False
    return any(b[j:j+len(a)]==a for j in range(len(b)-len(a)+1))

def preference(critique,relevance,confidence):
    def relative(value,gain):
        return np.tanh(gain*(value-np.median(value,axis=0)))
    return (.88*relative(critique,.59)+1.06*relative(relevance,.66)+.38*relative(confidence,1.84))

def penalty(seq,orig,baseline):
    missing=len(set(seq))<min(3,len(set(orig)))
    fatigue=max(0.,stasis(seq)-max(.24,baseline+.19))
    return 1.43*fatigue+2.56*missing+4.3*copies(seq,orig)

def select_routes(scores,first,valid,rng,past,ref,gaps,orig,*,count=4,causal=None):
    from . import development
    paths,log_z=sample_routes(scores,first,valid,rng,count)
    if causal is not None:
        paths=np.concatenate([paths,causal],axis=0)
        count=len(paths)
    critique,returning=development.appraise(past,ref,valid,gaps,paths,relations=True)
    confidence=np.array([energy(scores,p,first,valid)-log_z for p in paths])/valid.sum(1)
    baseline=stasis(orig)
    score=preference(critique,returning,confidence)
    for j in range(len(first)):
        for i in range(count):
            seq=ref[j]+U[paths[i,j,valid[j]]]
            score[i,j]-=penalty(seq,orig,baseline)
    selected=np.argmax(score,axis=0)
    return paths[selected,np.arange(len(first))],baseline,selected

def develop(answers,events,intent,context,lo,hi,seed,arc):
    """Construct competing routes over performed rhythm, including
    chord-tone arrivals and new top notes. A conditional path sample
    depends on all future positions. No item is a source phrase.
    """
    from .arc import X
    from dataclasses import replace
    indices=[k for k,row in enumerate(answers) if 3<=len(row)<=F and
             sum(g.stroke for g in row)<.50*len(row)]
    if not indices or len(events)<3 or intent.support or intent.strummed:return answers,None
    group=[answers[k] for k in indices]
    past=cues(events,intent,context)
    a,pair,heads,ok,ref,first,z0,v0=prepare(group,past,intent.pulse,plan=True)
    n,t=a.shape[:2]
    source=pair+a[:,:,None,:]
    scores=source.copy()
    conf=float(intent.key.confidence)
    key=np.asarray(intent.key.weights)
    orig=np.array([max(e.notes) for e in events])
    contour=np.asarray(intent.theme.contour)
    motif=contour[:min(5,len(contour))]
    for i,row in enumerate(group):
        k=indices[i]
        m=len(row)
        notes=U+ref[i]
        names=notes%12
        valid=(notes>=max(lo,40))&(notes<=min(hi,85))
        if not valid.any():continue
        phase=np.array([g.pos for g in row])
        phase/=max(.1,float(phase[-1]))
        curve=np.interp(phase,X,arc.line[k])
        accent=np.array([g.weight for g in row])
        sings=np.zeros((m,12),'f')
        for j,g in enumerate(row):sings[j,list(g.harm.notes)]=1.
        # The written note range and sounding chord are soft controls.
        # A short passing tone may resolve into a later goal.
        z=sings[:,names]*(.29+.76*accent[:,None])
        z+=key[names]*(.73+.53*conf)
        z-=(.039+.045*min(1.,intent.span/10.))*np.minimum(abs(curve[:,None]-notes),15)
        z[0]+=.45*sings[0,names]-.71*(names==orig[-1]%12)
        z[-1]+=2.06*sings[-1,names]+.50*(names==intent.key.tonic)
        z[-1]-=.109*abs(notes-row[-1].pitch).clip(0,12)
        z[:,~valid]=-1.e4
        if intent.pedal is not None:
            z[:,notes==intent.pedal]+=(.28+1.03*accent)[:,None]
        score=scores[i,:m]
        score+=z[:,None,:]
        short=np.array([g.gap*intent.pulse for g in row[:-1]])<.19
        score[1:]-=.107*np.maximum(abs(D)-3,0)[None,:,:]*short[:,None,None]
        score-=np.float32(.61 if intent.pedal is None else .32)*(D==0)
        score[-1]-=.16*np.maximum(abs(D)-4,0)
        if len(motif):
            count=min(len(motif),m-1)
            direction=-1. if k%3==1 else 1.
            want=motif[:count,None,None]*direction
            score[1:count+1]+=.35*(np.sign(want)==np.sign(D))+.39*np.exp(-.57*abs(want-D))
        # Phrase dialects vary in surprise, but every path has the same
        # pitch and performance limits, including on the first call.
        score/=1.17 if intent.role in ('invite','develop','counterline') else 1.05
    rng=np.random.default_rng([1046951,int(seed),context.count])
    gaps=np.ones(ok.shape,'f')
    for i,row in enumerate(group):gaps[i,:len(row)]=[g.gap*intent.pulse for g in row]
    alternate=np.random.default_rng([3136193,int(seed),context.count])
    causal=continue_lines(z0,v0,ref,scores,source,alternate)
    choice,baseline,route=select_routes(scores,first,ok,rng,past,ref,gaps,orig,causal=causal)
    out=list(answers)
    new=np.zeros(len(out),bool)
    # Keep alternative readings of an identical time plan available to
    # the later phrase and fingering comparison. Always score both.
    for i,row in enumerate(group):
        k=indices[i]
        if k%4==1:continue
        pitches=ref[i]+U[choice[i,:len(row)]]
        if not np.all((pitches>=40)&(pitches<=85)):continue
        if len(set(pitches))<min(3,len(pitches)) and len(set(orig))>=3:continue
        if np.ptp(pitches)<min(3.,np.ptp(orig)*.4):continue
        if copies(pitches,orig):continue
        new[k]=True
        held=softmax(heads['gate'][i],-1)@GATES
        force=softmax(heads['gain'][i],-1)@GAINS
        out[k]=[replace(g,pitch=int(p),ring=g.ring if g.finish or g.shaped else
               float(g.ring*.78+.22*held[j]),level=float(.86*g.level+.14*force[j]))
                for j,(g,p) in enumerate(zip(row,pitches))]
    played=[idx for idx,j in zip(indices,route) if j>=4 and new[idx]]
    return out,(indices,source,ok,ref,first,past,gaps,orig,baseline,played,new)

def grade(answers,pack):
    from . import development
    indices,score,valid,ref,first,past,gaps,orig,baseline,played,new=pack
    code=np.zeros(valid.shape,dtype='i')
    cost=np.zeros(len(indices))
    for i,k in enumerate(indices):
        row=answers[k]
        pitches=np.array([v.pitch for v in row])
        code[i,:len(row)]=np.clip(pitches-ref[i]+R,0,K-1)
        cost[i]=1.98*max(0.,stasis(pitches)-max(.18,baseline+.10))+3.2*copies(pitches,orig)
    q,r=development.appraise(past,ref,valid,gaps,code[None],relations=True)
    critique=q[0];returning=r[0]
    _,z=forward(score,first,valid)
    ll=(energy(score,code,first,valid)-z)/valid.sum(1)
    bonus=np.zeros(len(answers))
    # Penalize outliers, but avoid selecting an empty or unvarying reply
    # simply because the highest likelihood continuation stays put.
    bonus[indices]=.47*np.tanh((ll-np.median(ll))*1.2)+.68*np.tanh(
                          (critique-np.median(critique))*.57)+.79*np.tanh(
                          (returning-np.median(returning))*.55)-cost
    return bonus,dict(model=MODEL,candidates=indices,whole_phrase=np.flatnonzero(new).tolist(),
                critic=development.MODEL,causal=played,development=critique.round(4).tolist(),
                relationships=returning.round(4).tolist(),
                excess=cost.round(4).tolist(),
                logp=ll.round(4).tolist())
