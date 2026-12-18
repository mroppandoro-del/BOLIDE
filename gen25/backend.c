// An opt-in GGML CPU backend. Keep original tensors and op descriptors untouched.
// The pinned CPU backend supplies its own thread pool, quantizer and all other ops.
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EXPORT __declspec(dllexport)

typedef void (*kernel_t)(int,ggml_vec_dot_t,size_t,size_t,const uint8_t*,const uint8_t*,float*);
static struct ggml_backend_reg reg;
static struct ggml_backend_device device;
static ggml_backend_dev_t original;
static enum ggml_status (*compute_base)(ggml_backend_t,struct ggml_cgraph*);
static ggml_from_float_t quant;
static ggml_vec_dot_t ref;
static kernel_t kernel;
static int mode;
static int profiling;
static int chunk=48;
EXPORT void b_chunk(int size){chunk=size>0 && size<=1048576?size:0;}
static uint64_t stats[8];

static inline uint64_t now(void){
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint64_t)t.QuadPart;
}
EXPORT void b_stats(uint64_t *out,int reset){
    memcpy(out,stats,sizeof(stats));
    if(reset) memset(stats,0,sizeof(stats));
}
EXPORT void b_mode(int choice,int timing){
    mode=choice>=0 && choice<=14?choice:-1;
    profiling=timing;
}

#include "split.h"
#include "prefill.h"
#include "bank.h"

static void project(struct ggml_tensor *dst,const struct ggml_tensor *w,const struct ggml_tensor *x,
                    int ith,int nth,void *userdata) {
    struct job *job=(struct job*)userdata;
    const int iq=w->type==GGML_TYPE_IQ2_XXS;
    if(!iq && job->cached && reuse_projection(job->cached,dst,w,x->data,ith))return;
    volatile LONG *next=&job->next;
    const uint64_t start=(ith==0 && profiling)?now():0;
    const int n=(int)w->ne[0], rows=(int)w->ne[1]-job->rows;
    int lo=(int)((int64_t)rows*ith/nth),hi=(int)((int64_t)rows*(ith+1)/nth);
    _Alignas(64) uint8_t y[292*128];
    quant((const float*)x->data,y,n);
    if(iq && job->cached && reuse_projection(job->cached,dst,w,y,ith))return;
    int rc=0;
    if(ith==0 && job->rows)rc=gpu_start(job,y);
    const int step=(chunk>0 && chunk<=rows/(2*nth))?chunk:0;
    if(step)lo=ith*step;
    for(;;) {
        if(step)hi=MIN(rows,lo+step);
        if(iq)kernel(mode,ref,n,hi-lo,(const uint8_t*)w->data+(size_t)(job->rows+lo)*w->nb[1],y,(float*)dst->data+job->rows+lo);
        else for(int row=lo;row<hi;row++){
            vec_k[w->type](n,(float*)dst->data+row,0,(const uint8_t*)w->data+(size_t)row*w->nb[1],0,y,0,1);
        }
        if(!step)break;
        lo=step*nth+InterlockedExchangeAdd(next,step);
        if(lo>=rows)break;
    }
    if(ith==0 && job->rows)gpu_finish(job,w,y,(float*)dst->data,rc);
    if(ith==0 && profiling) {
        stats[0]++;
        stats[1]+=now()-start;
        stats[2]+=(uint64_t)rows*w->nb[1];
        stats[3]=nth;
    }
}
static int short_ok(struct ggml_tensor *t) {
    return short_kernel && t->ne[1]>=2 && t->ne[1]<=7;
}
static int eligible(struct ggml_tensor *t) {
    if(t->op!=GGML_OP_MUL_MAT || t->type!=GGML_TYPE_F32 || t->src[2])return 0;
    struct ggml_tensor *w=t->src[0], *x=t->src[1];
    if(!w || !x || x->type!=GGML_TYPE_F32)return 0;
    if(w->type!=GGML_TYPE_IQ2_XXS){
        if(!pool || !ordinary_k(w) || (recording?t->ne[1]!=proposal_width:t->ne[1]!=1))return 0;
    }else if(w->nb[0]!=66)return 0;
    int64_t n=w->ne[0];
    if(n<256 || n>32768 || n%256 || w->ne[1]<128 || w->ne[1]>1048576)return 0;
    if(w->nb[1]!=(size_t)n/256*w->nb[0] || x->nb[0]!=4 || t->nb[0]!=4)return 0;
    if(x->ne[0]!=n || t->ne[0]!=w->ne[1] || x->ne[1]!=t->ne[1] || x->ne[1]<1 || x->ne[1]>64)return 0;
    if(x->ne[1]>1 && (((!batch_enabled || (!frac && !fraction_wide)) && !short_ok(t)) ||
        x->nb[1]!=4*(size_t)n || t->nb[1]!=4*(size_t)t->ne[0]))return 0;
    for(int j=2;j<4;j++)if(w->ne[j]!=1 || x->ne[j]!=1 || t->ne[j]!=1)return 0;
    return w->data && x->data && t->data;
}
static enum ggml_status compute(ggml_backend_t b,struct ggml_cgraph *g) {
    const uint64_t start=profiling?now():0;
    enum ggml_status status;
    if(mode<0 || g->n_nodes<1 || g->n_nodes>1000000) {
        status=compute_base(b,g);
    } else {
        int num=0;
        for(int i=0;i<g->n_nodes;++i)num+=eligible(g->nodes[i]);
        if(!num)status=compute_base(b,g);
        else {
            struct ggml_cgraph tmp=*g;
            struct ggml_tensor *copies=malloc((recording?5:batch_enabled || short_kernel?4:1)*num*sizeof(*copies));
            struct job *progress=calloc((size_t)num,sizeof(struct job));
            tmp.nodes=malloc((g->n_nodes+3*num)*sizeof(*tmp.nodes));
            if(!copies || !tmp.nodes || !progress)status=compute_base(b,g);
            else {
                int z=0,offset=0;
                tmp.n_nodes=0;
                for(int i=0;i<g->n_nodes;++i){
                    struct ggml_tensor *t=g->nodes[i];
                    if(!eligible(t)){tmp.nodes[tmp.n_nodes++]=t;continue;}
                    struct job *j=&progress[z++];
                    if(t->src[0]->type!=GGML_TYPE_IQ2_XXS){
                        if(recording){
                            tmp.nodes[tmp.n_nodes++]=t;
                            tmp.nodes[tmp.n_nodes++]=custom(&copies[offset++],t,remember,1,j);
                        }else{
                            j->cached=lookup_projection(t->src[0]);
                            tmp.nodes[tmp.n_nodes++]=j->cached?custom(&copies[offset++],t,project,GGML_N_TASKS_MAX,j):t;
                        }
                        continue;
                    }
                    if(t->ne[1]==1 || batch_enabled)prepare(j,t->src[0]);
                    if(t->ne[1]==1){
                        j->cached=lookup_projection(t->src[0]);
                        tmp.nodes[tmp.n_nodes++]=custom(&copies[offset++],t,project,GGML_N_TASKS_MAX,j);
                    }else if(j->rows || short_ok(t)){
                        add_columns(&tmp,&copies[offset],t,j);
                        offset+=4;
                        if(recording && short_ok(t) && t->ne[1]==proposal_width)
                            tmp.nodes[tmp.n_nodes++]=custom(&copies[offset++],t,remember,1,j);
                    }else tmp.nodes[tmp.n_nodes++]=t;
                }
                if(tmp.size<tmp.n_nodes)tmp.size=tmp.n_nodes;
                status=compute_base(b,&tmp);
                if(batch_error){gpu_error=batch_error;status=GGML_STATUS_FAILED;}
            }
            free(tmp.nodes);
            free(copies);
            free(progress);
        }
    }
    if(profiling){stats[4]++;stats[5]+=now()-start;}
    return status;
}
static ggml_backend_t create(ggml_backend_dev_t dev,const char *params){
    ggml_backend_t b=original->iface.init_backend(original,params);
    if(!b)return NULL;
    compute_base=b->iface.graph_compute;
    b->device=dev;
    b->iface.graph_compute=compute;
    return b;
}
static ggml_backend_dev_t get(ggml_backend_reg_t r,size_t i){(void)r;return i==0?&device:NULL;}

// Called once before initializing one local inference session.
EXPORT ggml_backend_reg_t b_register(ggml_backend_reg_t base,ggml_from_float_t q,ggml_vec_dot_t v,kernel_t k){
    if(!base || base->api_version!=GGML_BACKEND_API_VERSION || !q || !v || !k)return NULL;
    original=base->iface.get_device(base,0);
    if(!original)return NULL;
    reg=*base;
    reg.iface.get_device=get;
    device=*original;
    device.reg=&reg;
    device.iface.init_backend=create;
    quant=q;ref=v;kernel=k;
    mode=-1;short_kernel=NULL;b_forget();
    return &reg;
}
