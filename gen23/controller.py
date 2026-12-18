"""Per-request feedback controller. Only wall time and verified progress enter the score."""
class Controller:
    def __init__(self,depth):
        self.width=min(depth,2)
        self.limit=depth
        self.baseline=None
        self.penalty=0
        self.blocked=0
        self.debt=0.
        self.probes=0
    def choose(self,left):
        if self.baseline is None or self.blocked or left<2:return 0
        return min(self.width,left-1)
    def observe(self,kind,width,hits,elapsed):
        if kind=='single':
            self.baseline=elapsed if self.baseline is None else .75*self.baseline+.25*elapsed
            self.blocked=max(0,self.blocked-1)
        elif kind=='draft':
            self.probes+=1
            delta=elapsed/self.baseline-(hits+1)
            self.debt=max(0.,.65*self.debt+delta)
            if delta<-.05 and hits==width:
                self.width=min(self.limit,self.width+1)
                self.penalty=max(0,self.penalty-1)
            elif delta>0:
                self.width=max(1,self.width-1)
            if self.debt>.45:
                self.penalty=min(6,self.penalty+1)
                self.blocked=2**self.penalty
                self.debt=0.
