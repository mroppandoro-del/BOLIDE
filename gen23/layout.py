"""Metadata-only GGUF inspection for deciding placement before allocating tensors."""
from pathlib import Path
import struct,math,sys,collections,json,hashlib
from fetch70 import ROOT,MODEL,DEST,SIZE
sys.path.insert(0,str(ROOT/'.deps'))
from gguf import GGMLQuantizationType,GGML_QUANT_SIZES

def inspect(path,expected_size=None,*,inherit=None,capture=None,tensors=None):
    with open(path,'rb') as f:
        def number(fmt):
            return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():
            n=number('Q')
            if n>16*1024**2:raise ValueError('string size')
            return f.read(n).decode()
        if f.read(4)!=b'GGUF' or number('I')!=3:raise ValueError('GGUF v3 required')
        nt,nk=number('Q'),number('Q')
        if max(nt,nk)>100000:raise ValueError('invalid fields')
        types='B b H h I i f ? str array Q q d'.split()
        meta={}
        for _ in range(nk):
            name=string()
            kind=number('I')
            if kind==9:
                t,n=number('I'),number('Q')
                if n>10000000:raise ValueError('array length')
                if t==8:
                    start=f.tell()
                    for _ in range(n):f.seek(number('Q'),1)
                    end=f.tell()
                    if name=='tokenizer.ggml.tokens':
                        f.seek(start)
                        meta['vocab_hash']=hashlib.sha256(f.read(end-start)).hexdigest()
                        meta['vocab']=n
                else:f.seek(n*struct.calcsize('<'+types[t]),1)
            else:meta[name]=string() if kind==8 else number(types[kind])
        if capture is not None:capture.update(meta)
        if inherit is not None:meta={**inherit,**meta}
        arch=meta['general.architecture']
        layers=[0]*meta[arch+'.block_count']
        quants=collections.Counter()
        other={}
        params=last=0
        for _ in range(nt):
            name=string()
            dim=number('I')
            if not 1<=dim<=4:raise ValueError(name)
            shape=[number('Q') for _ in range(dim)]
            kind=GGMLQuantizationType(number('I'))
            offset=number('Q')
            block,bytes_=GGML_QUANT_SIZES[kind]
            if shape[0]%block:raise ValueError(name)
            count=math.prod(shape)
            size=count//block*bytes_
            if tensors is not None:tensors.append((name,kind.name,shape,offset,size))
            params+=count
            quants[kind.name]+=size
            last=max(last,offset+size)
            if name.startswith('blk.'):layers[int(name.split('.')[1])]+=size
            else:other[name]=size
        align=meta.get('general.alignment',32)
        header=(f.tell()+align-1)//align*align
        size=expected_size or Path(path).stat().st_size
        if not 0<=size-header-last<align:raise ValueError((header,last,size))
        width=meta[arch+'.embedding_length']//meta[arch+'.attention.head_count']
        heads=meta.get(arch+'.attention.head_count_kv',meta[arch+'.attention.head_count'])
        kv=heads*(meta.get(arch+'.attention.key_length',width)+meta.get(arch+'.attention.value_length',width))*2
        return dict(architecture=arch,parameters=params,bytes=size,header=header,layers=layers,other=other,
                quant_bytes=dict(quants),kv_per_layer_token=kv,vocab=meta['vocab'],vocab_hash=meta['vocab_hash'])
if __name__=='__main__':
    if len(sys.argv)>1:info=inspect(sys.argv[1])
    elif MODEL.exists():info=inspect(MODEL)
    else:info=inspect(DEST/'0.block',SIZE)
    print(json.dumps(info))
