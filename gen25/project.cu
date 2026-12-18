// IQ2_XXS x Q8_K. Use the AVX2 eight-lane FP reduction, not a new sum order.
typedef unsigned char u8;
typedef unsigned short u16;
__device__ __forceinline__ int dot4(int a,int b){
    int r;
    asm("dp4a.s32.s32 %0,%1,%2,0;" : "=r"(r) : "r"(a),"r"(b));
    return r;
}
__device__ __forceinline__ float fp16(u16 h){
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(h));
    return v;
}
template<int kind>
__device__ __forceinline__ int group(const u8 *w,const int *act,const int *lut,int j,int k) {
    const u8 *p=w+2+j*8;
    unsigned s=((const u16*)p)[2] | (((unsigned)((const u16*)p)[3])<<16);
    int ix=k>>1;
    int v=p[ix], b=(s>>(7*ix))&127;
    int weights;
    if(kind==0){
        weights=__ldg(lut+2*(v+256*b)+(k&1));
    }else{
        int m=__ldg(lut+2*v+(k&1));
        int mask=__ldg(lut+512+2*b+(k&1));
        weights=__vsub4(m^mask,mask);
    }
    return dot4(weights,act[8*j+k])*(2*(s>>28)+1);
}
template<int kind,int lanes>
__device__ void project(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr) {
    int i=threadIdx.x%lanes;
    int k=i%8;
    int row=(blockDim.x*blockIdx.x+threadIdx.x)/lanes;
    if(row>=nr)return;
    float acc=0;
    int nb=n/256;
    w+=row*nb*66;
    for(int b=0;b<nb;b++){
        const u8 *p=w+b*66;
        const u8 *q=x+b*292;
        int part=0;
        #pragma unroll
        for(int j=0;j<8;j+=lanes/8)
            part+=group<kind>(p,(const int*)(q+4),lut,j+i/8,k);
        #pragma unroll
        for(int d=lanes/2;d>=8;d/=2)
            part+=__shfl_xor_sync(0xffffffff,part,d);
        float d=__fmul_rn(fp16(*(const u16*)p),*(const float*)q);
        acc=__fmaf_rn((float)part,d,acc);
    }
    #pragma unroll
    for(int z=4;z;z>>=1)
        acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,z));
    if(i==0)y[row]=acc*0.125f;
}
#define K(A,B) extern "C" __global__ void iq##A##_##B(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr){project<A,B>(w,x,y,lut,n,nr);}
K(0,32)
K(0,16)
K(0,8)
K(1,32)
K(1,16)
K(1,8)
// Coalesce host reads into 16-block stripes per row before LUT decoding.
template<int L,int stride>
__device__ void tile(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr) {
    constexpr int R=128/L;
    constexpr int Q=16;
    constexpr int W=Q*66/16;
    __shared__ int4 tiledata[R*(W+stride)];
    int nb=n/256;
    int row0=blockIdx.x*R;
    int row=row0+threadIdx.x/L;
    int i=threadIdx.x%L, k=i&7;
    float acc=0;
    for(int base=0;base<nb;base+=Q){
        for(int j=threadIdx.x;j<R*W;j+=128){
            int r=j/W, b=j-r*W;
            const int4* addr=(const int4*)(w+((row0+r)*nb+base)*66);
            tiledata[r*(W+stride)+b]=addr[b];
        }
        __syncthreads();
        const u8 *local=(const u8*)(tiledata+(threadIdx.x/L)*(W+stride));
        #pragma unroll 4
        for(int b=0;b<Q;b++){
            const u8 *p=local+66*b;
            const u8 *q=x+292*(base+b);
            int part=0;
            #pragma unroll
            for(int j=0;j<8;j+=L/8)part+=group<1>(p,(const int*)(q+4),lut,j+i/8,k);
            #pragma unroll
            for(int d=L/2;d>=8;d/=2)part+=__shfl_xor_sync(0xffffffff,part,d);
            float scale=__fmul_rn(fp16(*(const u16*)p),*(const float*)q);
            acc=__fmaf_rn((float)part,scale,acc);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int z=4;z;z>>=1)acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,z));
    if(i==0)y[row]=acc*0.125f;
}
#define T(A,B,D) extern "C" __global__ void iq##A##_##B(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr){tile<B,D>(w,x,y,lut,n,nr);}
T(2,32,0)
T(2,16,0)
T(2,8,0)
T(3,32,1)
T(3,16,1)
T(3,8,1)
// Multiple RHS vectors. Eight columns and up on the pinned CPU build use one
// integer inner product per 256-value slab, then a particular FP32 FMA order.
__device__ __forceinline__ int decode4(const u8 *p,int k,const int *lut,unsigned s) {
    int ix=k>>1,idx=p[ix],b=(s>>(7*ix))&127;
    int m=__ldg(lut+2*idx+(k&1));
    int mask=__ldg(lut+512+2*b+(k&1));
    return __vsub4(m^mask,mask);
}
template<int L,int B,bool tiled>
__device__ void columns(const u8 *w,const u8 *x,float *y,const int *lut,int n,int nr,int cols) {
    constexpr int R=128/L,Q=16,W=Q*66/16;
    __shared__ int4 cache[R*(W+1)];
    int nb=n/256;
    int row0=blockIdx.x*R;
    int row=row0+threadIdx.x/L;
    int i=threadIdx.x%L,k=i&7;
    int colbase=blockIdx.y*B;
    float acc[B]={};
    for(int base=0;base<nb;base+=Q){
        for(int j=threadIdx.x;j<R*W;j+=128){
            int r=j/W, b=j-r*W;
            const int4* addr=(const int4*)(w+((row0+r)*nb+base)*66);
            cache[r*(W+1)+b]=addr[b];
        }
        __syncthreads();
        const u8 *local=(const u8*)(cache+(threadIdx.x/L)*(W+1));
        #pragma unroll 1
        for(int b=0;b<Q;b++){
            const u8 *p=local+66*b;
            float dx=fp16(*(const u16*)p);
            const u8 *q=x+292*(base+b);
            int parts[B]={};
            #pragma unroll
            for(int j=0;j<8;j+=L/8){
                int g=j+i/8;
                const u8 *z=p+2+g*8;
                unsigned s=((const u16*)z)[2] | (((unsigned)((const u16*)z)[3])<<16);
                int v=decode4(z,k,lut,s);
                #pragma unroll
                for(int u=0;u<B;u++){
                    int c=colbase+u;
                    if(c<cols){
                        int a=__ldg((const int*)(q+4+c*nb*292)+8*g+k);
                        parts[u]+=dot4(v,a)*(2*(s>>28)+1);
                    }
                }
            }
            #pragma unroll
            for(int u=0;u<B;u++){
                int c=colbase+u;
                if(c<cols){
                    int sum=parts[u];
                    #pragma unroll
                    for(int d=L/2;d>=(tiled?1:8);d/=2)sum+=__shfl_xor_sync(0xffffffff,sum,d);
                    float dy=__ldg((const float*)(q+c*nb*292));
                    if(tiled)
                        acc[u]=__fmaf_rn(__fmul_rn((float)sum,dx*0.125f),dy,acc[u]);
                    else
                        acc[u]=__fmaf_rn((float)sum,__fmul_rn(dx,dy),acc[u]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int u=0;u<B;u++){
        int c=colbase+u;
        if(!tiled) {
            #pragma unroll
            for(int d=4;d;d>>=1)acc[u]=__fadd_rn(acc[u],__shfl_xor_sync(0xffffffff,acc[u],d));
            acc[u]*=0.125f;
        }
        if(c<cols && !i)y[row+nr*c]=acc[u];
    }
}
#define MULTI(L,B,V) extern "C" __global__ void many##L##_##B##_##V(const u8*w,const u8*x,float*y,const int*lut,int n,int nr,int cols){columns<L,B,V>(w,x,y,lut,n,nr,cols);}
MULTI(32,4,0)
MULTI(16,4,0)
MULTI(8,4,0)
MULTI(32,8,1)
MULTI(16,8,1)
MULTI(8,8,1)
MULTI(32,16,1)
MULTI(16,16,1)
MULTI(8,16,1)
