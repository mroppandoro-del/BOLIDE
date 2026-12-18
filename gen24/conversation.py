"""In-memory chat on top of the existing generation loop."""
import ctypes as c
import sys

class ChatRunner:
    def __init__(self,m):self.runner=m
    def __getattr__(self,k):return getattr(self.runner,k)
    def reset(self):self.runner.rewind(0)
    def encode(self,messages,raw=False):
        m=self.runner
        if hasattr(m,'m'):
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            ll=m.m
            template=ll.metadata.get('tokenizer.chat_template')
            if not template:raise ValueError('Chat template missing. Use --raw without --chat.')
            def piece(i):return ll.detokenize([i],special=True).decode() if i>=0 else ''
            fmt=Jinja2ChatFormatter(template,piece(ll.token_eos()),piece(ll.token_bos()))
            return ll.tokenize(fmt(messages=messages).prompt.encode(),add_bos=False,special=True)
        from runtime import P,I,B
        template=m.api('model_chat_template',c.c_char_p,P,P)(m.model,None)
        if not template:raise ValueError('Chat template missing. Use --raw without --chat.')
        apply=m.api('chat_apply_template',I,c.c_char_p,P,c.c_size_t,B,P,I)
        fields=[v[k].encode() for v in messages for k in ('role','content')]
        msg=(c.c_char_p*len(fields))(*fields)
        buf=c.create_string_buffer(sum(map(len,fields))*2+65536)
        n=apply(template,msg,len(messages),True,buf,len(buf))
        if not 0<n<=len(buf):raise ValueError('Chat formatting failed')
        tokens=(I*m.context)()
        count=m.encode_fn(m.vocab,buf.raw[:n],n,tokens,m.context,True,True)
        if count<=0:return range(m.context+1)
        return list(tokens[:count])

class Conversation:
    def __init__(self):self.messages=[]
    def inputs(self,source,model,limit,reserve):
        for text in source:
            if text.strip()=='/exit':return
            if text.strip()=='/new':
                self.messages.clear()
                model.reset()
                print('New conversation.',file=sys.stderr)
                continue
            history=self.messages+[dict(role='user',content=text)]
            while len(model.encode(history,False))+reserve>limit:
                if len(history)==1:break
                history=history[2:]
            else:
                if len(history)<=len(self.messages):print('Dropped older turns to fit the context.',file=sys.stderr)
                self.messages=history
                yield history
                continue
            print('Message too long. Shorten it or increase --context.',file=sys.stderr)
    def reply(self,text):self.messages.append(dict(role='assistant',content=text))
