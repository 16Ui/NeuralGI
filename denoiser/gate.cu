__device__ float fp(unsigned short b){
 float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(b)); return x;
}
extern "C" __global__ void compose13(int n,unsigned short* y,V* raw,V* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 y+=6*i;
 out[i]=V(fp(y[0])+fp(y[3]),fp(y[1])+fp(y[4]),fp(y[2])+fp(y[5]))*raw[4*i+3];
}
extern "C" __global__ void gate13(int n,V* rgb,float* raw,float* prior,int* ids,float* valid,float* flow,float* prev,float* next,V* out,float* weights){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int j=ids[i];
 float* p=prev+6*j;float* dest=next+6*i;
 V a=rgb[i],b=*(V*)p,d=a-b;
 float l=(a.x+a.y+a.z)/3,mu=p[3],sq=p[4],age=p[5];
 float nx=flow[2*i],ny=flow[2*i+1];
 float x[8]={(fabsf(d.x)+fabsf(d.y)+fabsf(d.z))*10/3,fabsf(l-mu)*10,
  sqrtf(fmaxf(sq-mu*mu,0))*10,age/12,sqrtf(nx*nx+ny*ny)*.25f,
  (1-dot(((V*)raw)[4*i+2],((V*)prior)[4*j+2]))*60,
  fabsf(raw[12*n+i]-prior[12*n+j])*10,l};
 float logit=weights[80];
 #pragma unroll
 for(int k=0;k<8;k++){
  float val=weights[64+k];
  #pragma unroll
  for(int m=0;m<8;m++)val+=weights[8*k+m]*fminf(3,fmaxf(x[m],0));
  logit+=weights[72+k]*fmaxf(0,val);
 }
 float w=valid[i]*age/(age+1);
 out[i]=a+(b-a)*(valid[i]/(1+__expf(-logit)));
 *(V*)dest=out[i];dest[3]=l+(mu-l)*w;dest[4]=l*l+(sq-l*l)*w;dest[5]=fminf(age*valid[i]+1,12);
}
