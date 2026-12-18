"""Inspect first-column residuals across scalar and batched calls on the same KV."""
import argparse,json,re
from kernel_tools import *
from runtime import backend,Runner,P,I,B
from parity import CASES

class Header(c.Structure):
    _fields_=[('type',I),('buffer',P),('ne',c.c_int64*4),('nb',c.c_size_t*4)]

class Trace:
    def __init__(self,api,args):
        self.api=api
        self.active=False
        self.args=args
        self.current={}
        self.match=re.compile(args.names)
        self.failed=None
        self.g=g=c.CDLL(str(DLL/'ggml-base.dll'))
        self.label=bind(g,'ggml_get_name',c.c_char_p,P)
        self.op=bind(g,'ggml_op_desc',c.c_char_p,P)
        self.fetch=bind(g,'ggml_backend_tensor_get',None,P,P,c.c_size_t,c.c_size_t)
        self.cb=c.CFUNCTYPE(B,P,B,P)(self.capture)
    def __call__(self,name,*types):
        fn=self.api(name,*types)
        if name!='context_default_params':return fn
        def override():
            params=fn()
            params.callbacks[0]=c.cast(self.cb,P)
            if self.args.flash is not None:params.enums[4]=self.args.flash
            return params
        return override
    def capture(self,t,ask,user):
        if not self.active or self.failed:return not ask
        try:
            label=self.label(t).decode()
            if ask:return bool(self.match.search(label))
            h=Header.from_address(t)
            if h.type!=0 or h.nb[0]!=4 or not 1<=h.ne[0]<300000:return True
            v=np.empty(h.ne[0],np.float32)
            self.fetch(t,v.ctypes.data,0,v.nbytes)
            self.current[label]=(self.op(t).decode(),list(h.ne),v)
            return True
        except BaseException as err:
            self.failed=err
            return False
    def inspect(self,m,ids):
        self.current={}
        self.active=True
        try:
            logits=m.eval(ids,True)[0].copy()
        finally:
            self.active=False
            if self.failed:raise self.failed
        self.current['logits']=('output',[m.size],logits)
        return self.current
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--case',choices=CASES,default='open')
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--flash',type=int,choices=[-1,0,1])
    p.add_argument('--widths',nargs='+',type=int,default=[2,4,1])
    p.add_argument('--names',default='(l_out|ffn_out|attn_out|kqv_out)-[0-9]+$|-(0|1|70|79)$|^result_')
    a=p.parse_args()
    print(json.dumps(dict(options={**vars(a),'model':a.model.name})),flush=True)
    with backend() as api:
        trace=Trace(api,a)
        with Runner(trace,a.model,a.layers,512,a.threads) as m:
            ids=m.encode(CASES[a.case],True)
            y,_=m.align(ids)
            token=int(y.argmax())
            ref=trace.inspect(m,[token])
            for width in a.widths:
                m.rewind(len(ids))
                cmp=trace.inspect(m,[token]+ids[:width-1])
                for label,(op,shape,x) in ref.items():
                    if label not in cmp:continue
                    _,bs,y=cmp[label]
                    if y.shape!=x.shape:continue
                    print(json.dumps(dict(width=width,label=label,op=op,shape=shape,batch_shape=bs,
                        changed=int(np.count_nonzero(x.view('u4')!=y.view('u4'))),
                        max_diff=float(np.abs(x-y).max()),value=int(x.argmax()),observed=int(y.argmax()))))
                sys.stdout.flush()
if __name__=='__main__':main()
