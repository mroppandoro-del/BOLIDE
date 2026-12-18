"""A bounded, ephemeral cache of CPU projections for a single proposal window."""
from contextlib import contextmanager
import ctypes as c
import numpy as np
from runtime import bind,P,I

class Bank:
    def __init__(self,ex,mib=192):
        if not 1<=mib<=512:raise ValueError('Projection budget must be in 1..512 MiB')
        self.pool=np.empty(mib<<20,dtype=np.uint8)
        self.begin=bind(ex.bridge,'b_begin',I,P,c.c_size_t,I)
        self.index=bind(ex.bridge,'b_column',I,I)
        self.forget=bind(ex.bridge,'b_forget',None)
        self.read=bind(ex.bridge,'b_bank_stats',None,P,I)
        self.active=False
    def column(self,col):
        if not self.active or self.index(col):raise RuntimeError('Invalid proposal index')
    @contextmanager
    def propose(self,m,ids):
        if self.active or not 2<=len(ids)<=7:raise ValueError('Expected 2 to 7 columns')
        pos=len(m.history)
        if self.begin(self.pool.ctypes.data,self.pool.nbytes,len(ids)):
            raise RuntimeError('This runtime cannot capture short-batch CPU projections')
        self.active=True
        try:
            # Discard speculative logits and rewind the entire proposal. The
            # original single-token graph writes every committed KV position.
            m.eval(ids)
            m.rewind(pos)
            yield self
        finally:
            self.forget()
            self.active=False
    def stats(self):
        v=(c.c_uint64*8)()
        self.read(v,1)
        return dict(zip(('stored','stored_bytes','hits','mismatches','weight_bytes_skipped',
                         'overflow','peak_bytes','output_bytes'),v))
