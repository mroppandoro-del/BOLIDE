// Optional INT8 matrix path, compiled separately from the ordinary DP4A kernel.
// PTX ISA 8.2 section 9.7.13.4.3 defines the m8n8k16 fragment layout.
__device__ __forceinline__ void slab8(int va,int vb,int &lo,int &hi){
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(lo),"+r"(hi) : "r"(va),"r"(vb));
}
template<int V,int Q>
__device__ void mma_columns(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr,int cols) {
    constexpr int W=Q*66/16;
    // Two warps per block. Each warp decodes eight rows once for 8*V columns.
    __shared__ int4 data[16*(W+1)];
    int warp=threadIdx.x>>5;
    int lane=threadIdx.x&31;
    int group=lane>>2, k=lane&3;
    int row0=blockIdx.x*16+warp*8;
    int row=row0+group, nb=n/256;
    int col0=blockIdx.y*8*V;
    int4 *cache=data+warp*8*(W+1);
    float sum0[V]={},sum1[V]={};
    for(int base=0;base<nb;base+=Q){
        for(int i=lane;i<8*W;i+=32){
            int r=i/W, b=i%W;
            cache[r*(W+1)+b]=((const int4*)(w+((row0+r)*nb+base)*66))[b];
        }
        __syncwarp();
        const u8 *local=(const u8*)(cache+group*(W+1));
        #pragma unroll 1
        for(int b=0;b<Q;b++){
            const u8 *p=local+b*66;
            float dx=fp16(*(const u16*)p)*0.125f;
            int a[V]={},z[V]={};
            const u8 *q=x+(base+b)*292;
            #pragma unroll 2
            for(int j=0;j<8;j++){
                const u8 *t=p+2+8*j;
                unsigned s=((const u16*)t)[2]|((unsigned)((const u16*)t)[3]<<16);
                int m0=decode4(t,k,lut,s);
                int m1=decode4(t,k+4,lut,s);
                int sc=2*(s>>28)+1;
                #pragma unroll
                for(int v=0;v<V;v++){
                    int c=col0+8*v+group;
                    const int *act=(const int*)(q+(c<cols?c:0)*nb*292+4);
                    int lo=0,hi=0;
                    slab8(m0,__ldg(act+j*8+k),lo,hi);
                    slab8(m1,__ldg(act+j*8+k+4),lo,hi);
                    a[v]+=lo*sc;
                    z[v]+=hi*sc;
                }
            }
            #pragma unroll
            for(int v=0;v<V;v++){
                int c=col0+v*8+2*k;
                float d0=__ldg((const float*)(q+(c<cols?c:0)*nb*292));
                float d1=__ldg((const float*)(q+((c+1)<cols?c+1:0)*nb*292));
                sum0[v]=__fmaf_rn(__fmul_rn((float)a[v],dx),d0,sum0[v]);
                sum1[v]=__fmaf_rn(__fmul_rn((float)z[v],dx),d1,sum1[v]);
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for(int v=0;v<V;v++){
        int c=col0+8*v+2*k;
        if(c<cols)y[row+nr*c]=sum0[v];
        if(c+1<cols)y[row+nr*(c+1)]=sum1[v];
    }
}
#define MMA(V,Q) extern "C" __global__ void mma##V##_##Q(const u8*w,const u8*x,float*y,const int*lut,int n,int nr,int cols){mma_columns<V,Q>(w,x,y,lut,n,nr,cols);}
MMA(1,8)
MMA(1,16)
MMA(2,8)
MMA(2,16)
MMA(4,8)
MMA(4,16)
