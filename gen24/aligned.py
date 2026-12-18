"""Reuse only whole prompt batches, retaining original scalar evaluation boundaries."""
class Aligned:
    def __init__(self,runner):
        self.inner=runner
        self.prompt=[]
    def __getattr__(self,key):
        return getattr(self.inner,key)
    def align(self,prefix):
        m=self.inner
        common=0
        for i,(a,b) in enumerate(zip(self.prompt,prefix[:-1])):
            if i>=len(m.history) or a!=b or a!=m.history[i]:break
            common+=1
        common-=common%m.batch
        self.prompt=[]
        m.rewind(common)
        for j in range(common,len(prefix),m.batch):
            y=m.eval(prefix[j:j+m.batch])[0]
        self.prompt=prefix.copy()
        return y,common
