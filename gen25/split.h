// Register a prefix of an independent, read-only view of the GGUF. The default
// scheduler can copy an entire tensor to its device at >=32 columns. Registering
// just a prefix of the scheduler's own pointer breaks such transfers on Windows.
typedef int (*register_fn)(void*,size_t,unsigned);
typedef int (*unregister_fn)(void*);
typedef int (*get_ptr_fn)(void**,void*,unsigned);
typedef int (*sync_fn)(void*);
typedef int (*copy_fn)(void*,const void*,size_t,int,void*);
typedef int (*launch_fn)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
typedef int (*error_fn)(void);
struct gpu_api {
    register_fn pin;
    unregister_fn unpin;
    get_ptr_fn mapped;
    sync_fn sync;
    copy_fn copy;
    launch_fn launch;
    error_fn clear;
    void *stream,*device_x,*device_y,*host_x,*host_y,*lut,*fn_wide,*fn_short;
};
static struct gpu_api gpu;
#define TABLE_MAX 640
struct region {
    const void *key;
    size_t size;
    void *host,*device;
    int n,rows,capacity;
};
static struct region regions[TABLE_MAX];
struct view { const uint8_t *start; size_t len; };
static struct view views[256];
static int nviews;
static uint64_t mapping_stats[5];
static uintptr_t mapped_lo,mapped_hi,mapped_base;
EXPORT void b_mapping_stats(uint64_t *out,int reset) {
    memcpy(out,mapping_stats,sizeof(mapping_stats));
    if(reset)memset(mapping_stats,0,sizeof(mapping_stats));
}
EXPORT int b_view(const uint8_t *p,size_t len) {
    if(!gpu.stream || !p || !len || nviews>=256 || ((uintptr_t)p&4095))return -1;
    views[nviews++]=(struct view){p,len};
    return 0;
}
static const uint8_t *alias_weights(const uint8_t *p,size_t required) {
    uint64_t t=now();
    if((uintptr_t)p<mapped_lo || (uintptr_t)p>=mapped_hi || required>mapped_hi-(uintptr_t)p){
        MEMORY_BASIC_INFORMATION info;
        if(!VirtualQuery(p,&info,sizeof(info)) || info.Type!=MEM_MAPPED)return NULL;
        mapped_base=(uintptr_t)info.AllocationBase;
        mapped_lo=(uintptr_t)info.BaseAddress;
        mapped_hi=mapped_lo+info.RegionSize;
        mapping_stats[0]++;
    }
    mapping_stats[1]+=now()-t;
    size_t offset=(uintptr_t)p-mapped_base;
    for(int i=0;i<nviews;i++){
        if(offset>views[i].len || required>views[i].len-offset)continue;
        const uint8_t *alias=views[i].start+offset;
        // Validate all bytes to be used, even for split or repacked tensors.
        t=now();
        int ok=alias!=p && !memcmp(alias,p,required);
        mapping_stats[2]+=now()-t;
        if(ok)return alias;
    }
    return NULL;
}
static size_t pin_limit=0, reserved=0;
static int count=0, frac=0, fraction_wide=0, min_mb=40, pin_percent=0, gpu_error=0;
static int direct=0, suspended=0;
static uint64_t gs[10];
static void *many_small,*many_tiled;
static int batch_enabled=0, batch_error=0;
static uint64_t many_stats[6];
struct job {
    volatile LONG next;
    struct region *part;
    struct projection *cached;
    int rows;
    char pad[32];
};
EXPORT int b_attach(struct gpu_api *api,int percent,int min_size,size_t limit){
    if(count || gpu.stream || percent<1 || percent>60 || !api || min_size<1)return -1;
    gpu=*api;pin_percent=percent;min_mb=min_size;pin_limit=limit;gpu_error=0;
    return 0;
}
EXPORT int b_split(int percent,int wide) {
    if(percent<0 || percent>pin_percent || wide<0 || wide>pin_percent)return -1;
    frac=percent;fraction_wide=wide;
    return 0;
}
static int release_mappings(void){
    int err=0;
    if(gpu.stream)err=gpu.sync(gpu.stream);
    for(int i=0;i<count;++i)if(regions[i].host){
        int r=gpu.unpin(regions[i].host);
        if(r)err=r;
    }
    count=0;reserved=0;
    return err;
}
// The caller must install a pre-eval guard on the only active target runner.
// A direct prefix may never overlap the scheduler's full-matrix DMA.
EXPORT int b_direct(int enable){
    if(!gpu.stream || count || nviews)return -1;
    direct=enable;
    return 0;
}
EXPORT int b_suspend(int pause){
    if(!direct || !gpu.stream)return -1;
    suspended=pause;
    return pause && count?release_mappings():0;
}
EXPORT int b_detach(void){
    int err=release_mappings();
    direct=0;suspended=0;pin_percent=0;frac=0;fraction_wide=0;
    many_small=many_tiled=NULL;batch_enabled=batch_error=0;nviews=0;
    mapped_lo=mapped_hi=mapped_base=0;
    memset(&gpu,0,sizeof(gpu));
    return err;
}
EXPORT void b_gpu_stats(uint64_t *out,int reset){
    gs[4]=count;
    gs[5]=reserved;
    gs[6]=gpu_error;
    memcpy(out,gs,sizeof(gs));
    if(reset)memset(gs,0,sizeof(gs));
}
static void prepare(struct job *j,const struct ggml_tensor *w) {
    if(suspended || !pin_percent || gpu_error || (!frac && !fraction_wide))return;
    int n=(int)w->ne[0],rows=(int)w->ne[1];
    size_t stride=w->nb[1], size=(size_t)rows*stride;
    if(n%4096 || ((uintptr_t)w->data&15) || rows>65536 || size<((size_t)min_mb<<20))return;
    int portion=n>16384?fraction_wide:frac;
    int take=(rows*portion/100)&~15;
    if(take<16)return;
    for(int i=0;i<count;i++) {
        if(regions[i].key==w->data) {
            if(regions[i].device && regions[i].n==n && rows==regions[i].rows && take<=regions[i].capacity) {
                j->part=&regions[i];j->rows=take;
            }
            return;
        }
    }
    if(count>=TABLE_MAX)return;
    struct region *r=&regions[count++];
    *r=(struct region){.key=w->data,.size=size,.n=n,.rows=rows,.capacity=(rows*pin_percent/100)&~15};
    const uint8_t *alias=direct?w->data:alias_weights(w->data,(size_t)r->capacity*stride);
    if(!alias){gs[9]++;return;}
    uintptr_t lo=(uintptr_t)alias & ~(uintptr_t)4095;
    size_t off=(uintptr_t)alias-lo;
    size_t bytes=(off+(size_t)r->capacity*stride+4095)&~(size_t)4095;
    if(reserved+bytes>pin_limit || bytes>size+off)return;
    uint64_t tp=now();
    int rc=gpu.pin((void*)lo,bytes,10);
    mapping_stats[3]+=now()-tp;
    if(rc){gs[7]++;gs[8]=rc;gpu.clear();return;}
    void *p=NULL;
    tp=now();
    rc=gpu.mapped(&p,(void*)lo,0);
    mapping_stats[4]+=now()-tp;
    if(rc){gpu.unpin((void*)lo);gs[7]++;gs[8]=rc;gpu.clear();return;}
    r->host=(void*)lo;
    r->device=(uint8_t*)p+off;
    reserved+=bytes;
    j->part=r;
    j->rows=take;
}
static int gpu_start(const struct job *j,const void *q) {
    const struct region *r=j->part;
    int n=r->n, rows=j->rows;
    void *w=r->device;
    size_t bytes=292*(size_t)(n/256);
    memcpy(gpu.host_x,q,bytes);
    int rc=gpu.copy(gpu.device_x,gpu.host_x,bytes,1,gpu.stream);
    if(rc)return rc;
    int wide=(n>16384);
    void *args[]={&w,&gpu.device_x,&gpu.device_y,&gpu.lut,&n,&rows};
    rc=gpu.launch(wide?gpu.fn_wide:gpu.fn_short,rows/(wide?4:16),1,1,128,1,1,0,gpu.stream,args,NULL);
    if(rc)return rc;
    return gpu.copy(gpu.host_y,gpu.device_y,(size_t)rows*4,2,gpu.stream);
}
static void gpu_finish(const struct job *j,const struct ggml_tensor *w,const uint8_t *q,float *dst,int rc) {
    uint64_t t=now();
    int sync_err=gpu.sync(gpu.stream);
    gs[0]++;gs[1]+=now()-t;gs[2]+=w->nb[1]*j->rows;
    if(rc || sync_err) {
        gpu_error=rc?rc:sync_err;
        gs[3]++;
        gpu.clear();
        kernel(mode,ref,w->ne[0],j->rows,w->data,q,dst);
    } else memcpy(dst,gpu.host_y,(size_t)j->rows*4);
}
