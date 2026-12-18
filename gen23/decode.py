"""Greedy, streaming generation. The target alone commits token IDs."""
import time,hashlib
from controller import Controller

def lookup(h,limit):
    if limit<=0:return []
    n=len(h)
    for k in range(min(16,n//2),3,-1):
        for i in range(n-k-1,-1,-1):
            if h[i:i+k]==h[-k:]:
                return h[i+k:i+k+limit]
    return []

def generate(target,prompt,count,mode='scalar',draft=None,depth=3,raw=False,reuse=True,emit=None,verifier=None,policy=None):
    if mode not in ('scalar','lookup','draft','auto','adaptive','joint','guarded'):raise ValueError(mode)
    if mode=='guarded' and (verifier is None or policy is None):raise ValueError('Missing guarded verifier')
    if mode in ('draft','joint') and draft is None:raise ValueError('Draft required')
    if not 1<=depth<=16:raise ValueError('Draft depth')
    if verifier is not None and (depth>6 or mode=='joint'):raise ValueError('Verified windows require depth 1 to 6 and separate prefill')
    ids=target.encode(prompt,raw)
    n=len(ids)
    if not 1<=count or n+count>target.context:raise ValueError(f'{n} prompt + {count} outputs exceed context {target.context}')
    if not reuse:
        target.rewind(0)
        if draft:draft.rewind(0)
    h=ids.copy()
    sha=hashlib.sha256()
    stamps=[]
    stopped=False
    def commit(y):
        nonlocal stopped
        sha.update(y)
        t=int(y.argmax())
        h.append(t)
        stamps.append(time.perf_counter()-begin)
        stopped=not raw and target.eog(target.vocab,t)
        if emit and not stopped:emit(t)
    begin=time.perf_counter()
    steps=[]
    costs=[]
    wait=0.
    joint_count=0
    # Only combine fresh prompts fitting a single batch. Preserve normal prefix reuse.
    if mode=='joint' and not target.history and n<target.batch and count>1:
        k=min(depth,count-1,target.batch-n)
        guesses=lookup(h,k)
        if not guesses:
            guesses=draft.propose(h,k)
            wait=time.perf_counter()-begin
        rows=target.eval(h+guesses,True)
        common=0
        for j,y in enumerate(rows[n-1:]):
            commit(y)
            if stopped or j==len(guesses) or h[-1]!=guesses[j]:break
        joint_count=len(stamps)
        steps.append(('joint',len(guesses),joint_count-1))
        costs.append(time.perf_counter()-begin)
    else:
        vec,common=target.align(h)
        commit(vec)
    tick=time.perf_counter()
    initial_count=len(stamps)
    # Bound recovery after misses. Periodically retry after a cooldown.
    misses=0
    cooldown=0
    controller=Controller(depth)
    while len(h)<n+count and not stopped:
        step_start=time.perf_counter()
        left=n+count-len(h)
        guesses=lookup(h,min(depth if verifier is not None else 15,left-1)) if mode in ('auto','lookup','adaptive','joint') else []
        kind='lookup' if guesses else 'single'
        if mode=='guarded':
            kind,guesses,duration=policy.propose(h,min(depth,left-1),draft)
            wait+=duration
        elif cooldown:cooldown-=1
        elif draft and mode in ('draft','auto','adaptive','joint') and left>1 and not guesses and (mode!='adaptive' or (controller.choose(left) and getattr(draft,'proposal_cost',0.)<controller.baseline)):
            before=time.perf_counter()
            k=min(left-1,depth if mode=='draft' or not misses else 1)
            if mode=='adaptive':k=controller.choose(left)
            guesses=draft.propose(h,k)
            duration=time.perf_counter()-before
            wait+=duration
            if mode=='adaptive' and not hasattr(draft,'proposal_cost'):
                draft.proposal_cost=duration/k
            kind='draft'
        target.rewind(len(h)-1)
        ids_to_check=[h[-1]]+guesses
        hits=0
        if verifier is not None and guesses:
            with verifier.propose(target,ids_to_check):
                for j,token in enumerate(ids_to_check):
                    verifier.column(j)
                    commit(target.eval([token])[0])
                    if stopped or j==len(guesses) or h[-1]!=guesses[j]:break
                    hits+=1
        else:
            outputs=target.eval(ids_to_check,True)
            for j,y in enumerate(outputs):
                commit(y)
                if stopped or j==len(guesses) or h[-1]!=guesses[j]:break
                hits+=1
        if kind=='draft' and mode=='auto':
            misses=misses+1 if hits==0 else 0
            if misses>=2:
                cooldown=3
                misses=0
        costs.append(time.perf_counter()-step_start)
        if mode=='adaptive':controller.observe(kind,len(guesses),hits,costs[-1])
        if mode=='guarded':policy.observe(kind,len(guesses),hits,costs[-1])
        steps.append((kind,len(guesses),hits))
    end=time.perf_counter()
    tokens=h[n:]
    target.rewind(len(h)-1)
    gaps=[v-u for u,v in zip(stamps,stamps[1:])]
    return dict(text=target.text(tokens[:-1] if stopped else tokens),tokens=tokens,prompt_tokens=n,reused=common,
            mode=mode,depth=depth,eog=stopped,sha=sha.hexdigest(),trace=steps,step_s=costs,first_s=stamps[0],
            wall_s=end-begin,decode_s=end-tick,tps=(len(tokens)-initial_count)/(end-tick) if len(tokens)>initial_count else None,
            initial_count=initial_count,overall_tps=len(tokens)/(end-begin),
            draft_s=wait,draft_cost=getattr(draft,"proposal_cost",None),max_gap_s=max(gaps,default=0),stamps=stamps)
