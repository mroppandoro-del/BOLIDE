"""Bound proposal length by observed time per committed token and draft confidence."""
import time,math
import numpy as np
from decode import lookup

class Forecast:
    def __init__(self):
        self.baseline=None
        self.samples={}
        self.draft_s=0.
        self.cooldown=0
        self.lookup_pause=0
        self.debt=0.
        self.hits=0
        self.tested=0
        self.trace=[]

    def propose(self,h,limit,draft):
        self.draft_s=0.
        if limit<1:return 'single',[],0.
        guesses=lookup(h,min(3,limit)) if not self.lookup_pause else []
        self.lookup_pause=max(0,self.lookup_pause-1)
        if guesses:return 'lookup',guesses,0.
        if self.cooldown:
            self.cooldown-=1
            return 'single',[],0.
        if draft is None:return 'single',[],0.
        # A single target evaluation establishes local costs. Cap lookahead at
        # four columns because this kernel must reload each stripe after four.
        if self.baseline is None:return 'single',[],0.
        t=time.perf_counter()
        y,_=draft.align(h)
        confidence=[]
        chance=1.
        progress=1.
        agreement=(self.hits+3.0)/(self.tested+4.0)
        for _ in range(min(limit,3)):
            choice=int(y.argmax())
            p=float(1./np.exp(y-y[choice]).sum(dtype=np.float64))
            if not math.isfinite(p):break
            confidence.append(round(p,4))
            chance*=min(.995,.68*math.sqrt(p)+.32*agreement)
            # The first pass consumes one true input. Include the expected bonus
            # token in the expected number of verified steps.
            projected=progress+chance
            width=len(guesses)+2
            floor={2:1.17,3:1.39,4:1.63}[width]
            # Observed fixed cost strips out the separate draft and scalar tail.
            fixed=self.samples.get(width,self.baseline*floor)
            seconds=fixed+.13*self.baseline*projected
            if seconds>self.baseline*projected*.99:break
            if guesses and chance<.26:break
            guesses.append(choice)
            progress=projected
            if len(guesses)>=min(limit,3):break
            if chance<.42:break
            y=draft.eval([choice])[0]
        self.draft_s=time.perf_counter()-t
        self.trace.append(dict(p=confidence,k=len(guesses),cost=self.draft_s))
        return ('draft' if guesses else 'abstain'),guesses,self.draft_s

    def observe(self,kind,width,hits,elapsed):
        if width==0:
            cost=max(1e-6,elapsed-self.draft_s)
            self.baseline=cost if self.baseline is None else .8*self.baseline+.2*cost
            if kind=='abstain':self.cooldown=1
            return
        if kind=='lookup':
            if hits==0:self.lookup_pause=4
            return
        self.hits+=hits
        self.tested+=min(width,hits+1)
        if self.baseline is None:return
        estimate=max(0.,elapsed-self.draft_s-.13*self.baseline*(hits+1))
        self.samples[width+1]=.65*self.samples.get(width+1,estimate)+.35*estimate
        self.debt=max(0.,self.debt*.7+elapsed/self.baseline-hits-1.)
        if self.debt>.55:
            self.cooldown=min(8,max(2,round(2*self.debt)))
            self.debt=0.
