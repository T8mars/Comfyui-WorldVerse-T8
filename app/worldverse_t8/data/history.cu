// Local WorldVerse-AR INT8 history. One warp stores one group of 64 BF16 values.
// Use round-to-nearest-even at the BF16 scale boundary and for signed codes.
typedef unsigned short bf;
typedef signed char i8;

__device__ __forceinline__ float unpack_bf(bf x) {
    return __uint_as_float(unsigned(x)<<16);
}
__device__ __forceinline__ bf pack_bf(float x) {
    unsigned u=__float_as_uint(x);
    return bf((u+32767u+((u>>16)&1u))>>16);
}

extern "C" __global__ void pack_history(const bf *x, i8 *q, bf *scale, int groups) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int g=idx>>5;
    if(g>=groups) return;
    int lane=idx&31;
    int i=g*64+lane;
    float a=unpack_bf(x[i]), b=unpack_bf(x[i+32]);
    float peak=fmaxf(fabsf(a),fabsf(b));
    #pragma unroll
    for(int d=16;d;d>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    bf storage=pack_bf(__fdiv_rn(fmaxf(peak,1.e-7f),127.f));
    if(lane==0) scale[g]=storage;
    float s=unpack_bf(storage);
    q[i]=i8(__float2int_rn(fminf(127.f,fmaxf(-127.f,__fdiv_rn(a,s)))));
    q[i+32]=i8(__float2int_rn(fminf(127.f,fmaxf(-127.f,__fdiv_rn(b,s)))));
}

// Write the prefix directly to the final concatenation buffer. Leave the tail intact.
extern "C" __global__ void unpack_history(const i8 *q, const bf *scale, bf *out, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    out[i]=pack_bf(float(q[i])*unpack_bf(scale[i>>6]));
}
