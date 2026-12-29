// T8 packed matrix helpers. No CUDA build headers, libtorch symbols or ABI dependency.
typedef unsigned short bf;
typedef unsigned char byte;

__device__ __forceinline__ float bf_value(bf x) {
    return __uint_as_float(unsigned(x)<<16);
}

__device__ __forceinline__ bf to_bf(float x) {
    unsigned b=__float_as_uint(x);
    return bf((b+32767u+((b>>16)&1u))>>16);
}

__device__ __forceinline__ float round_bf(float x) { return bf_value(to_bf(x)); }

// Shared RMS over all heads of a token, then per-head complex rotary pairs.
// Round both BF16 intermediates as in the reference Wan RMSNorm implementation.
extern "C" __global__ void rms_rotary(const bf *x,const bf *w,const float *phase,bf *out,
                                     int cols,int head_dim,int sequence,float eps) {
    __shared__ float sum[8];
    const int t=threadIdx.x, row=blockIdx.x, pos=row*cols;
    float norm=0.f;
    for(int i=2*t;i<cols;i+=512) {
        float a=bf_value(x[pos+i]),b=bf_value(x[pos+i+1]);
        norm+=a*a+b*b;
    }
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1)
        norm+=__shfl_down_sync(0xffffffff,norm,offset);
    if(!(t&31)) sum[t>>5]=norm;
    __syncthreads();
    if(t==0) {
        float total=0.f;
        #pragma unroll
        for(int i=0;i<8;i++) total+=sum[i];
        sum[0]=rsqrtf(total/float(cols)+eps);
    }
    __syncthreads();
    float inv=sum[0];
    const int start=(row%sequence)*head_dim;
    for(int i=t*2;i<cols;i+=512) {
        float a=round_bf(round_bf(bf_value(x[pos+i])*inv)*bf_value(w[i]));
        float b=round_bf(round_bf(bf_value(x[pos+i+1])*inv)*bf_value(w[i+1]));
        int j=start+i%head_dim;
        float cosine=phase[j],sine=phase[j+1];
        out[pos+i]=to_bf(a*cosine-b*sine);
        out[pos+i+1]=to_bf(a*sine+b*cosine);
    }
}

__device__ __forceinline__ byte to_e4m3(float x) {
    unsigned sign=__float_as_uint(x)>>31;
    float v=fminf(fabsf(x),448.f);
    unsigned n=__float_as_uint(v);
    unsigned p=0;
    if(n<(121u<<23)) {
        p=__float2uint_rn(v*512.f);
    } else {
        n=n-(120u<<23);
        p=(n+0x7ffffu+((n>>20)&1u))>>20;
    }
    return byte(p|(sign<<7));
}

__device__ __forceinline__ float e4m3(byte b) {
    unsigned mag=b&127;
    float v=mag<8?float(mag)/512.f:__uint_as_float((120u<<23)+(mag<<20));
    return (b&128)?-v:v;
}

__device__ __forceinline__ float fp16p(unsigned short b) {
    unsigned mag=b&32767;
    return mag<1024?float(mag)/16777216.f:__uint_as_float((112u<<23)+(mag<<13));
}

__device__ __forceinline__ byte to_e2m1(float x) {
    float v=fabsf(x);
    int m=(v>.25f)+(v>.75f)+(v>1.25f)+(v>1.75f)+(v>2.5f)+(v>3.5f)+(v>5.f);
    return byte(m+(x<0?8:0));
}

// Reducing unsigned BF16 magnitudes avoids materializing a full abs(x) temporary.
// Arguments are 16-byte aligned, all real channel widths are multiples of 64.
extern "C" __global__ void peak_bf(const uint4 *x, unsigned *peak, int vectors) {
    __shared__ unsigned cache[8];
    unsigned t=threadIdx.x, mag=0;
    for(int i=blockIdx.x*blockDim.x+t;i<vectors;i+=blockDim.x*gridDim.x) {
        uint4 v=x[i];
        unsigned a[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int j=0;j<4;j++) {
            mag=max(mag,a[j]&0x7fffu);
            mag=max(mag,(a[j]>>16)&0x7fffu);
        }
    }
    #pragma unroll
    for(int d=16;d>0;d>>=1)
        mag=max(mag,__shfl_down_sync(0xffffffff,mag,d));
    if((t&31)==0) cache[t>>5]=mag;
    __syncthreads();
    if(t==0) {
        #pragma unroll
        for(int j=1;j<8;j++) mag=max(mag,cache[j]);
        atomicMax(peak,mag<<16);
    }
}

extern "C" __global__ void post_fp4(uint4 *y,const float *ga,const float *gb,const uint4 *bias,
                                    int width,int vectors,int has_bias) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=vectors) return;
    float gain=(*ga)*(*gb);
    uint4 v=y[i], b={0,0,0,0};
    if(has_bias) b=bias[i%width];
    unsigned data[4]={v.x,v.y,v.z,v.w}, add[4]={b.x,b.y,b.z,b.w};
    #pragma unroll
    for(int j=0;j<4;j++) {
        float lo=round_bf(bf_value(bf(data[j]))*gain);
        float hi=round_bf(bf_value(bf(data[j]>>16))*gain);
        if(has_bias) {
            lo+=bf_value(bf(add[j]));
            hi+=bf_value(bf(add[j]>>16));
        }
        data[j]=unsigned(to_bf(lo))|(unsigned(to_bf(hi))<<16);
    }
    uint4 result={data[0],data[1],data[2],data[3]};
    y[i]=result;
}

// Single-pass AR modulation and residual gates. Keep the same intermediate
// BF16 rounding boundaries as the unfused multiply followed by addition.
__device__ __forceinline__ unsigned ar_pair(unsigned x,unsigned slope,unsigned base,int gate) {
    unsigned pair=0;
    #pragma unroll
    for(int s=0;s<=16;s+=16) {
        float a=bf_value(bf(x>>s)),b=bf_value(bf(slope>>s));
        float c=bf_value(bf(base>>s));
        if(!gate) b=round_bf(1.f+b);
        pair|=unsigned(to_bf(round_bf(a*b)+c))<<s;
    }
    return pair;
}

extern "C" __global__ void ar_mix(const uint4 *x,const uint4 *slope,const uint4 *base,
                                  uint4 *out,int width,int vectors,int gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=vectors) return;
    int col=i%width;
    uint4 ix=x[i], ib=base[gate?i:col], is=slope[col];
    uint4 y={ar_pair(ix.x,is.x,ib.x,gate), ar_pair(ix.y,is.y,ib.y,gate),
             ar_pair(ix.z,is.z,ib.z,gate), ar_pair(ix.w,is.w,ib.w,gate)};
    out[i]=y;
}

// One thread per 16-channel block. Emit each E4M3 scaling factor directly
// at the corresponding cuBLAS 128x4 tile address, and pack E2M1 in pairs.
extern "C" __global__ void pack_fp4(const bf *x,byte *y,byte *scales,const float *global_s,int cols,int groups) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=groups) return;
    float a[16];
    float max_abs=1.e-8f;
    #pragma unroll
    for(int pass=0;pass<2;pass++) {
        uint4 v=((const uint4*)x)[2*i+pass];
        unsigned vals[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int j=0;j<4;j++) {
            int p=8*pass+2*j;
            a[p]=bf_value(bf(vals[j]));
            a[p+1]=bf_value(bf(vals[j]>>16));
            max_abs=fmaxf(max_abs,fmaxf(fabsf(a[p]),fabsf(a[p+1])));
        }
    }
    byte s=to_e4m3(fmaxf(1.f/512.f,max_abs/(6.f*global_s[0])));
    int row=i/(cols/16), k=i%(cols/16);
    int base=((row/128)*(cols/64)+(k/4))*512;
    scales[base+(row%32)*16+((row/32)%4)*4+(k%4)]=s;
    float inv=1.f/(e4m3(s)*global_s[0]);
    unsigned long long word=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        byte code=byte(to_e2m1(a[j*2]*inv)|(to_e2m1(a[j*2+1]*inv)<<4));
        word|=((unsigned long long)code)<<(j*8);
    }
    ((unsigned long long*)y)[i]=word;
}

// One CTA per row, 256 threads. Keep the reduction in the block to avoid global temporaries.
extern "C" __global__ void pack_rows(const bf *x,byte *y,float *scales,int cols,int isfp8) {
    __shared__ float levels[8];
    int t=threadIdx.x, row=blockIdx.x;
    int base=row*cols;
    float peak=0.f;
    for(int j=t;j<cols;j+=256)
        peak=fmaxf(peak,fabsf(bf_value(x[base+j])));
    #pragma unroll
    for(int d=16;d>0;d>>=1)
        peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
    if((t&31)==0) levels[t>>5]=peak;
    __syncthreads();
    if(t==0) {
        float high=1.e-8f;
        #pragma unroll
        for(int j=0;j<8;j++) high=fmaxf(high,levels[j]);
        levels[0]=high/(isfp8?448.f:127.f);
        scales[row]=levels[0];
    }
    __syncthreads();
    float inv=1.f/levels[0];
    for(int j=t;j<cols;j+=256) {
        float a=bf_value(x[base+j])*inv;
        y[base+j]=isfp8?to_e4m3(a):byte(__float2int_rn(a));
    }
}

extern "C" __global__ void post_rows(bf *y,const float *s,const float *w,const bf *bias,int cols,int length,int hasbias) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=length) return;
    int j=i%cols;
    float val=round_bf(bf_value(y[i])*s[i/cols]);
    val=round_bf(val*w[j]);
    if(hasbias) val+=bf_value(bias[j]);
    y[i]=to_bf(val);
}

extern "C" __global__ void unpack_rows(const byte *weight,const float *scale,bf *output,int n,int cols,int fp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float x=fp?e4m3(weight[i]):float((signed char)weight[i]);
    output[i]=to_bf(x*round_bf(scale[i/cols]));
}

// GGML Q4_K. Each 144-byte super-block stores two positive FP16 scales,
// 8 scale/min pairs of 6 bits each, then four groups of 32 nibble pairs.
extern "C" __global__ void unpack_q4_k(const byte *src,bf *dst,int pairs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs) return;
    const int b=i>>7, lane=i&127, group=(lane>>5)*2;
    const byte *p=src+b*144;
    float ds=fp16p(((const unsigned short*)p)[0]);
    float dm=fp16p(((const unsigned short*)p)[1]);
    const byte *s=p+4;
    unsigned packed=p[16+lane];
    #pragma unroll
    for(int side=0;side<2;side++) {
        int j=group+side;
        unsigned sc=j<4?(s[j]&63):((s[j+4]&15)|((s[j-4]>>6)<<4));
        unsigned mn=j<4?(s[j+4]&63):((s[j+4]>>4)|((s[j]>>6)<<4));
        unsigned code=(packed>>(4*side))&15;
        float val=(ds*float(sc))*float(code)-dm*float(mn);
        dst[b*256+j*32+(lane&31)]=to_bf(val);
    }
}

extern "C" __global__ void unpack_pairs(const byte *weight,const byte *packed_scale,const float *global_s,
                                       bf *output,int pairs,int fp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs) return;
    float scale=fp?e4m3(packed_scale[i>>3])*global_s[0]:
                   fp16p(((const unsigned short*)packed_scale)[i>>5]);
    scale=round_bf(scale);
    unsigned b=weight[i];
    #pragma unroll
    for(int k=0;k<2;k++) {
        unsigned c=(b>>(k*4))&15;
        float v;
        if(fp) {
            unsigned m=c&7;
            v=m<4?float(m)*.5f:(m<6?float(m-2):float(m-4)*2.f);
            if(c&8) v=-v;
        } else v=float(int(c)-8);
        output[i*2+k]=to_bf(v*scale);
    }
}
