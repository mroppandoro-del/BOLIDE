typedef void (*columns_t)(int,size_t,size_t,const uint8_t*,const uint8_t*,float*,size_t,size_t,size_t,size_t);
static columns_t short_kernel;
static _Alignas(64) uint8_t q_small[292*128*7];
EXPORT void b_short(columns_t fn) { short_kernel=fn; }
// GPU and CPU write disjoint rows. Keep the original GGML CPU GEMM and its
// rounding order. Two additional CPU graph nodes launch and join the GPU work.
EXPORT int b_prefill(void *small,void *tiled,int enable) {
    if(enable && (!gpu.stream || !small || !tiled))return -1;
    many_small=small;many_tiled=tiled;batch_enabled=enable;
    return 0;
}
EXPORT void b_many_stats(uint64_t *out,int reset) {
    memcpy(out,many_stats,sizeof(many_stats));
    if(reset)memset(many_stats,0,sizeof(many_stats));
}
static void enqueue_columns(struct ggml_tensor *dst,const struct ggml_tensor *w,
       const struct ggml_tensor *x,int ith,int nth,void *data) {
    (void)dst;(void)w;(void)nth;
    if(ith || batch_error)return;
    const struct job *j=data;
    int n=(int)x->ne[0], rows=j->rows, cols=(int)x->ne[1];
    size_t qstride=292*(size_t)(n/256);
    uint64_t t=now();
    for(int c=0;c<cols;c++){
        const float *col=(const float*)((const uint8_t*)x->data+c*x->nb[1]);
        uint8_t *base=rows?(uint8_t*)gpu.host_x:q_small;
        quant(col,base+c*qstride,n);
    }
    if(!rows)return;
    void *device_weights=j->part->device;
    int tile=cols>=8?8:4, group=cols>=8?8:4;
    void *args[]={&device_weights,&gpu.device_x,&gpu.device_y,&gpu.lut,&n,&rows,&cols};
    int rc=gpu.copy(gpu.device_x,gpu.host_x,qstride*cols,1,gpu.stream);
    if(!rc)rc=gpu.launch(cols>=8?many_tiled:many_small,rows/group,(cols+tile-1)/tile,1,
                         128,1,1,0,gpu.stream,args,NULL);
    if(!rc)rc=gpu.copy(gpu.host_y,gpu.device_y,(size_t)cols*rows*4,2,gpu.stream);
    if(rc)batch_error=rc;
    many_stats[0]++;
    many_stats[1]+=now()-t;
    many_stats[3]+=w->nb[1]*rows*((cols+tile-1)/tile);
    many_stats[4]+=qstride*cols;
    many_stats[5]+=(size_t)cols*rows*4;
}
static void join_columns(struct ggml_tensor *dst,const struct ggml_tensor *w,
       const struct ggml_tensor *x,int ith,int nth,void *data) {
    (void)w;(void)nth;
    if(ith)return;
    const struct job *j=data;
    const uint64_t t=now();
    int rc=gpu.sync(gpu.stream);
    if(rc)batch_error=rc;
    if(batch_error)return;
    for(int c=0;c<x->ne[1];c++) {
        memcpy((uint8_t*)dst->data+c*dst->nb[1],(float*)gpu.host_y+c*j->rows,(size_t)j->rows*4);
    }
    many_stats[2]+=now()-t;
}
static struct ggml_tensor *custom(struct ggml_tensor *c,const struct ggml_tensor *src,
         ggml_custom2_op_t fn,int tasks,struct job *j) {
    *c=*src;
    c->op=GGML_OP_MAP_CUSTOM2;
    const struct ggml_map_custom2_op_params params={fn,tasks,j};
    memcpy(c->op_params,&params,sizeof(params));
    return c;
}
static void short_columns(struct ggml_tensor *dst,const struct ggml_tensor *w,
       const struct ggml_tensor *x,int ith,int nth,void *data) {
    struct job *j=data;
    if(batch_error)return;
    const int rows=(int)w->ne[1]-j->rows;
    const int n=(int)x->ne[0], cols=(int)x->ne[1];
    const int step=32;
    const uint8_t *q=j->rows?(const uint8_t*)gpu.host_x:q_small;
    for(int lo=step*ith;lo<rows;lo=step*nth+InterlockedExchangeAdd(&j->next,step)) {
        const int start=j->rows+lo;
        const int nr=MIN(rows-lo,step);
        short_kernel(0,n,nr,(const uint8_t*)w->data+start*w->nb[1],q,
            (float*)dst->data+start,dst->nb[1]/4,cols,292,(size_t)(n/256)*292);
    }
    if(!ith){stats[6]++;stats[7]+=w->nb[1]*rows;}
}
static void add_columns(struct ggml_cgraph *tmp,struct ggml_tensor *cs,
         struct ggml_tensor *t,struct job *j) {
    tmp->nodes[tmp->n_nodes++]=custom(cs,t,enqueue_columns,1,j);
    if(short_kernel && t->ne[1]<8){
        tmp->nodes[tmp->n_nodes++]=custom(cs+1,t,short_columns,GGML_N_TASKS_MAX,j);
        if(j->rows)tmp->nodes[tmp->n_nodes++]=custom(cs+2,t,join_columns,1,j);
        return;
    }
    struct ggml_tensor *tail=cs+1, *w=cs+2;
    *tail=*t;
    *w=*t->src[0];
    w->data=(uint8_t*)w->data+j->rows*w->nb[1];
    w->ne[1]-=j->rows;
    tail->data=(uint8_t*)tail->data+j->rows*tail->nb[0];
    tail->ne[0]-=j->rows;
    tail->src[0]=w;
    tmp->nodes[tmp->n_nodes++]=tail;
    tmp->nodes[tmp->n_nodes++]=custom(cs+3,t,join_columns,1,j);
}
