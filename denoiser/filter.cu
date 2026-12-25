// Full resolution edge-aware wavelet pyramid. Values stay in irradiance space.
struct __align__(16) Pair14 { unsigned short v[8]; };
__device__ void store14(unsigned short *p,V a,V b){
 p[0]=halfbits(a.x);p[1]=halfbits(a.y);p[2]=halfbits(a.z);
 p[3]=halfbits(b.x);p[4]=halfbits(b.y);p[5]=halfbits(b.z);
}
template<int step> __device__ __forceinline__ void wave14(const V *__restrict__ raw,const Pair14 *__restrict__ prev,Pair14 *__restrict__ next,unsigned short *__restrict__ x,int w,int h){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 int row=i/w,col=i%w;
 const float *dep=(const float*)(raw+4*w*h);
 V norm=raw[4*i+2],a,b;float z=dep[i],sum=0;
 #pragma unroll
 for(int dy=-1;dy<=1;dy++){
  #pragma unroll
  for(int dx=-1;dx<=1;dx++){
   int j=min(h-1,max(0,row+dy*step))*w+min(w-1,max(0,col+dx*step));
   float k=weight(norm,raw[4*j+2],z,dep[j],12.f/step)*((dx==0?1.f:.65f)*(dy==0?1.f:.65f));
   V ca,cb;
   if(step==1){ca=raw[4*j];cb=raw[4*j+1];}
   else{
     Pair14 p=prev[j];
     ca=V(fp(p.v[0]),fp(p.v[1]),fp(p.v[2]));
     cb=V(fp(p.v[3]),fp(p.v[4]),fp(p.v[5]));
   }
   a=a+ca*k;b=b+cb*k;sum+=k;
  }
 }
 a=a/sum;b=b/sum;
 if(step!=4){Pair14 p={};store14(p.v,a,b);next[i]=p;}

 if(step==4){
  // Interleave both scales in two aligned 16-byte transactions.
  Pair14 packed[2];
  packed[0]=prev[i];
  unsigned short *t=(unsigned short*)packed;
  store14(t+6,a,b);
  t[12]=halfbits(norm.x);t[13]=halfbits(norm.y);t[14]=halfbits(norm.z);t[15]=halfbits(z*.1f);
  ((Pair14*)x)[2*i]=packed[0];((Pair14*)x)[2*i+1]=packed[1];
 }
}
extern "C" __global__ void resolve14(int n,unsigned short *delta,V *raw,V *out,const unsigned short *input){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const unsigned short *x=input+16*i;
 Pair14 pair=((Pair14*)delta)[i];
 unsigned short *q=pair.v;
 float a[6];
 #pragma unroll
 for(int c=0;c<6;c++){
   a[c]=fmaxf(0.f,fp(q[c])+fp(x[6+c]));
   q[c]=halfbits(a[c]);
 }
 ((Pair14*)delta)[i]=pair;
 out[i]=V(a[0]+a[3],a[1]+a[4],a[2]+a[5])*raw[4*i+3];
}

extern "C" __global__ void wave1(V *raw,Pair14 *prev,Pair14 *next,unsigned short *x,int w,int h){wave14<1>(raw,prev,next,x,w,h);}

extern "C" __global__ void wave2(V *raw,Pair14 *prev,Pair14 *next,unsigned short *x,int w,int h){wave14<2>(raw,prev,next,x,w,h);}

extern "C" __global__ void wave4(V *raw,Pair14 *prev,Pair14 *next,unsigned short *x,int w,int h){wave14<4>(raw,prev,next,x,w,h);}
