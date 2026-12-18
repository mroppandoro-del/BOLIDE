// Exact short-lived memoization of CPU matmuls across a proposal and its
// scalar verification. No speculative logit or KV entry is trusted.
struct projection {
    const void *weights;
    uint8_t *inputs,*outputs;
    size_t in_stride,out_stride;
    enum ggml_type type;
};
static ggml_vec_dot_t vec_k[GGML_TYPE_COUNT];
EXPORT void b_vec(int type,ggml_vec_dot_t dot){
    if(type>=GGML_TYPE_Q2_K && type<=GGML_TYPE_Q6_K)vec_k[type]=dot;
}
static int ordinary_k(const struct ggml_tensor *w){
    if(w->type<GGML_TYPE_Q2_K || w->type>GGML_TYPE_Q6_K ||
       !vec_k[w->type] || !w->buffer || !w->buffer->buft)return 0;
    ggml_backend_buffer_type_t bt=w->buffer->buft;
    const char *name=bt->iface.get_name(bt);
    // Only ordinary GGUF layout. Exclude repacked or optimized buffer types.
    if(!name || (strcmp(name,"CPU") && strcmp(name,"CPU_Mapped") && strcmp(name,"CUDA_Host")))return 0;
    static const unsigned sizes[]={84,110,144,176,210};
    return w->nb[0]==sizes[w->type-GGML_TYPE_Q2_K];
}
static struct projection saved[1024];
static int recording=0,n_saved=0,column=-1,proposal_width=0;
static uint8_t *pool;
static size_t used=0,capacity=0;
static uint64_t bank_stats[8];
EXPORT int b_begin(void *p,size_t size,int width){
    if(!p || !size || width<2 || width>7 || recording || !short_kernel || mode!=12)return -1;
    pool=p;capacity=size;used=0;n_saved=0;recording=1;column=-1;proposal_width=width;
    return 0;
}
EXPORT int b_column(int col){
    if(!pool || col<0 || col>=proposal_width)return -1;
    column=col;recording=0;
    return 0;
}
EXPORT void b_forget(void){
    recording=0;pool=NULL;capacity=0;used=0;n_saved=0;column=-1;proposal_width=0;
}
EXPORT void b_bank_stats(uint64_t *out,int reset){
    memcpy(out,bank_stats,sizeof(bank_stats));
    if(reset)memset(bank_stats,0,sizeof(bank_stats));
}
static void remember(struct ggml_tensor *dst,const struct ggml_tensor *w,
       const struct ggml_tensor *x,int ith,int nth,void *data) {
    (void)nth;
    if(ith || !recording || batch_error || x->ne[1]!=proposal_width)return;
    const struct job *j=data;
    const int iq=w->type==GGML_TYPE_IQ2_XXS;
    // Store the actual Q8_K bytes consumed by the IQ2 dot products. Other
    // projections retain their original FP32 input and native dispatch.
    const uint8_t *inputs=iq?(j->rows?(uint8_t*)gpu.host_x:q_small):x->data;
    const size_t stride=iq?(size_t)(w->ne[0]/256)*292:x->nb[1];
    const size_t xs=stride*proposal_width,ys=dst->nb[1]*proposal_width;
    if(n_saved>=1024 || xs+ys>capacity-used){bank_stats[5]++;return;}
    struct projection *p=&saved[n_saved++];
    *p=(struct projection){w->data,pool+used,pool+used+xs,stride,dst->nb[1],w->type};
    memcpy(p->inputs,inputs,xs);
    memcpy(p->outputs,dst->data,ys);
    used+=xs+ys;
    bank_stats[0]++;bank_stats[1]+=xs+ys;bank_stats[6]=MAX(bank_stats[6],used);
}
static struct projection *lookup_projection(const struct ggml_tensor *w) {
    if(column<0 || !pool)return NULL;
    for(int i=0;i<n_saved;i++){
        struct projection *p=&saved[i];
        const size_t stride=w->type==GGML_TYPE_IQ2_XXS?(size_t)(w->ne[0]/256)*292:w->ne[0]*4;
        if(p->weights==w->data && w->type==p->type && p->in_stride==stride && p->out_stride==w->ne[1]*4)return p;
    }
    return NULL;
}
static int reuse_projection(const struct projection *p,struct ggml_tensor *dst,
       const struct ggml_tensor *w,const void *input,int ith) {
    // All workers see the same immutable input at this point in the CPU graph.
    // An exact comparison, including FP sign and payload bits, guards every hit.
    if(memcmp(p->inputs+column*p->in_stride,input,p->in_stride)){
        if(!ith)bank_stats[3]++;
        return 0;
    }
    if(!ith) {
        memcpy(dst->data,p->outputs+column*p->out_stride,p->out_stride);
        bank_stats[2]++;
        bank_stats[4]+=w->ne[1]*w->nb[1];
        bank_stats[7]+=p->out_stride;
    }
    return 1;
}
