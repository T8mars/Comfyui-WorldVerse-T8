// WorldVerse Studio: tiled anisotropic Gaussian projection, CUDA C++ / NVRTC.
// Input: standard gzip SPZ 2 or 3 payload, without its 16-byte header.
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ int i24(const u8 *p) {
    unsigned word=(unsigned)p[0]|((unsigned)p[1]<<8)|((unsigned)p[2]<<16);
    return int(word<<8)>>8;
}

__device__ __forceinline__ float dc(u8 c) {
    return 0.5f+0.28209479177f*((float(c)/255.f)-0.5f)/0.15f;
}

__device__ __forceinline__ float dot3(const float *r, float x,float y,float z) {
    return r[0]*x+r[1]*y+r[2]*z;
}

extern "C" __global__ void project(const u8 *raw,int n,int ver,int degree,int frac,
                                      const float *V,const float *K,int w,int h,
                                      float *output,short4 *range,int *counts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    counts[i]=0;
    const float a=float(raw[9*n+i])/255.f;
    if(a<1.f/255.f) return;
    const u8 *pos=raw+9*i;
    float unit=1.f/float(1<<frac);
    float px=i24(pos)*unit,py=i24(pos+3)*unit,pz=i24(pos+6)*unit;
    float z=dot3(V+8,px,py,pz)+V[11];
    if (!(z>0.01f && z<1.e10f)) return;
    float xx=dot3(V,px,py,pz)+V[3], yy=dot3(V+4,px,py,pz)+V[7];
    float fx=K[0],fy=K[4],ix=1.f/z;
    float u=fx*xx*ix+K[2],v=fy*yy*ix+K[5];
    if (!isfinite(u)||!isfinite(v)) return;
    const u8 *r=raw+16*n+i*(ver==2?3:4);
    float q[4];
    float ss=0.f;
    if(ver==2) {
        #pragma unroll
        for(int j=0;j<3;j++) {
            q[j]=float(r[j])/127.5f-1.f;
            ss+=q[j]*q[j];
        }
        q[3]=sqrtf(fmaxf(0.f,1.f-ss));
    } else {
        unsigned b=unsigned(r[0])|(unsigned(r[1])<<8)|(unsigned(r[2])<<16)|(unsigned(r[3])<<24);
        int m=b>>30;
        #pragma unroll
        for(int j=3;j>=0;j--) {
            if(j==m) continue;
            float k=float(b&511)*(.70710678118655f/511.f);
            q[j]=(b&512)?-k:k;
            ss+=k*k;
            b>>=10;
        }
        q[m]=sqrtf(fmaxf(0.f,1.f-ss));
    }
    float qx=q[0],qy=q[1],qz=q[2],qw=q[3];
    float s=2.f/fmaxf(1.e-8f,qx*qx+qy*qy+qz*qz+qw*qw);
    float R[9]={1.f-s*(qy*qy+qz*qz),s*(qx*qy-qz*qw),s*(qx*qz+qy*qw),
                s*(qx*qy+qz*qw),1.f-s*(qx*qx+qz*qz),s*(qy*qz-qx*qw),
                s*(qx*qz-qy*qw),s*(qy*qz+qx*qw),1.f-s*(qx*qx+qy*qy)};
    float sx=fminf((w-K[2]+w*.15f)/fx,fmaxf(-(K[2]+w*.15f)/fx,xx*ix));
    float sy=fminf((h-K[5]+h*.15f)/fy,fmaxf(-(K[5]+h*.15f)/fy,yy*ix));
    float xx2=.3f,yy2=.3f,xy=0.f;
    #pragma unroll
    for(int j=0;j<3;j++) {
        float mag=__expf(float(raw[13*n+3*i+j])*.0625f-10.f);
        float ax=dot3(V,R[j],R[j+3],R[j+6]);
        float ay=dot3(V+4,R[j],R[j+3],R[j+6]);
        float az=dot3(V+8,R[j],R[j+3],R[j+6]);
        float dx=mag*fx*ix*(ax-sx*az);
        float dy=mag*fy*ix*(ay-sy*az);
        xx2+=dx*dx;
        xy+=dx*dy;
        yy2+=dy*dy;
    }
    float det=xx2*yy2-xy*xy;
    if(!(det>1.e-10f)) return;
    float limit=2.f*logf(fmaxf(a*255.f,1.f));
    float wx=sqrtf(limit*xx2)+.5f,wy=sqrtf(limit*yy2)+.5f;
    if(u+wx<0 || v+wy<0 || u-wx>=w || v-wy>=h) return;
    int minx=int(fmaxf(0.f,u-wx))/16,miny=int(fmaxf(0.f,v-wy))/16;
    int maxx=int(fminf(float(w-1),u+wx))/16,maxy=int(fminf(float(h-1),v+wy))/16;
    if(maxx<minx || maxy<miny) return;
    counts[i]=(maxx-minx+1)*(maxy-miny+1);
    range[i]=make_short4(minx,miny,maxx,maxy);
    float *o=output+12*i;
    o[0]=u;o[1]=v;o[2]=z;o[3]=a;
    o[4]=yy2/det;o[5]=-xy/det;o[6]=xx2/det;o[7]=limit;
    for(int j=0;j<3;j++) o[8+j]=dc(raw[10*n+3*i+j]);
    if(degree>0) {
        // Normalized world-space ray from the camera center toward the mean.
        float f=rsqrtf(xx*xx+yy*yy+z*z);
        float dx=(V[0]*xx+V[4]*yy+V[8]*z)*f;
        float dy=(V[1]*xx+V[5]*yy+V[9]*z)*f;
        float dz=(V[2]*xx+V[6]*yy+V[10]*z)*f;
        float sh[15]={
           -.488602512f*dy,.488602512f*dz,-.488602512f*dx,
           1.09254843f*dx*dy,-1.09254843f*dy*dz,.315391565f*(3*dz*dz-1),
           -1.09254843f*dx*dz,.546274215f*(dx*dx-dy*dy),
           -.59004359f*dy*(3*dx*dx-dy*dy),2.89061144f*dx*dy*dz,
           -.4570458f*dy*(5*dz*dz-1),.37317633f*dz*(5*dz*dz-3),
           -.4570458f*dx*(5*dz*dz-1),1.44530572f*dz*(dx*dx-dy*dy),
           -.59004359f*dx*(dx*dx-3*dy*dy)};
        int dim=(degree+1)*(degree+1)-1;
        const u8 *co=raw+(ver==2?19:20)*n+3*dim*i;
        for(int j=0;j<dim;j++)
            for(int c=0;c<3;c++) o[8+c]+=sh[j]*(int(co[j*3+c])-128)/128.f;
    }
    for(int j=0;j<3;j++) o[8+j]=fmaxf(0.f,o[8+j]);
}

extern "C" __global__ void enumerate_tiles(const float *projected,const short4 *range,
        const long long *ends,int n,int width,u64 *keys,int *ids) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    int off=i?int(ends[i-1]):0;
    if(ends[i]==off) return;
    short4 a=range[i];
    u32 bits=__float_as_uint(projected[i*12+2]);
    for(int y=a.y;y<=a.w;y++) {
        int base=y*((width+15)/16);
        for(int x=a.x;x<=a.z;x++) {
            keys[off]=(u64(base+x)<<32)|bits;
            ids[off]=i;
            off++;
        }
    }
}

extern "C" __global__ void intervals(const u64 *sorted,int length,int2 *ranges) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=length) return;
    u32 tile=sorted[j]>>32;
    if(!j || tile!=u32(sorted[j-1]>>32)) ranges[tile].x=j;
    if(j+1==length || tile!=u32(sorted[j+1]>>32)) ranges[tile].y=j+1;
}

extern "C" __global__ void composite(const float *gauss,const int2 *ranges,
                                          const int *indices,int w,int h,float *out) {
    __shared__ float4 geom[256],conic[256],rgb[256];
    int tid=threadIdx.x;
    int tile=blockIdx.x;
    int stride=(w+15)/16;
    int x=(tile%stride)*16+(tid&15);
    int y=(tile/stride)*16+(tid>>4);
    int2 bound=ranges[tile];
    float tr=1.f,r=0.f,g=0.f,b=0.f,dep=0.f;
    bool done=x>=w||y>=h;
    for(int first=bound.x;first<bound.y;first+=256) {
        if(__syncthreads_count(done)==256) break;
        int amount=min(256,bound.y-first);
        if(tid<amount) {
            const float4 *d=(const float4*)(gauss+12*indices[first+tid]);
            geom[tid]=d[0];conic[tid]=d[1];rgb[tid]=d[2];
        }
        __syncthreads();
        if(done) continue;
        for(int i=0;i<amount;i++) {
            float4 p=geom[i],q=conic[i];
            float dx=x+.5f-p.x,dy=y+.5f-p.y;
            float power=dx*dx*q.x+2.f*dx*dy*q.y+dy*dy*q.z;
            if(power>q.w || power<0.f) continue;
            float alpha=fminf(.999f,p.w*__expf(-.5f*power));
            if(alpha<1.f/255.f) continue;
            float weight=alpha*tr;
            r+=weight*rgb[i].x;g+=weight*rgb[i].y;b+=weight*rgb[i].z;
            dep+=weight*p.z;
            tr*=1.f-alpha;
            if(tr<=1.e-4f){done=true;break;}
        }
    }
    if(x>=w||y>=h) return;
    out+=5*(y*w+x);
    out[0]=fminf(r,1.f);out[1]=fminf(g,1.f);out[2]=fminf(b,1.f);
    out[3]=dep/fmaxf(1.e-8f,1.f-tr);out[4]=1.f-tr;
}
