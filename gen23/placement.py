"""Compute placement from actual GGUF row sizes and current device headroom."""
import subprocess,psutil,os
MiB=1<<20
def memory():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total','--format=csv,noheader,nounits'],text=True,timeout=6)
    free,total=map(int,output.splitlines()[0].split(','))
    return free*MiB,total*MiB,psutil.virtual_memory().available

def plan(info,ctx,limit=3072):
    free,total,available=memory()
    # This Ollama build counts the output head as the first offloaded unit.
    other=info['other']
    head=other.get('output.weight',other['token_embd.weight'])+other.get('output_norm.weight',0)
    gpu=head
    reserve=640*MiB
    budget=min(limit*MiB,free-reserve)
    if budget<head:raise MemoryError("Insufficient free VRAM for the output head")
    layers=0
    for layer in reversed(info['layers']):
        cost=layer+info['kv_per_layer_token']*ctx
        if gpu+cost>budget:break
        gpu+=cost
        layers+=1
    host_kv=(len(info['layers'])-layers)*info['kv_per_layer_token']*ctx
    payload=sum(info['layers'][-layers:]) if layers else 0
    if 'output.weight' in other:payload+=head
    return dict(gpu_free=free,gpu_total=total,available_ram=available,planned_layers=layers+1,
                layer_weight_bytes=payload,layer_weights_and_kv=gpu,host_weight_bytes=info['bytes']-payload,
                host_kv=host_kv,estimated_ram_left=available-(info['bytes']-payload)-host_kv-512*MiB)

