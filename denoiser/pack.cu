__device__ unsigned short halfbits(float v){
 unsigned short h;
 asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
 return h;
}
extern "C" __global__ void gather(int n,float* rgb,float* state,int* ids,float* valid,float* flow,unsigned short* frame,unsigned short* prior){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float x=flow[2*i],y=flow[2*i+1];
 for(int k=0;k<3;k++)frame[5*i+k]=halfbits(rgb[3*i+k]);
 frame[5*i+3]=halfbits(valid[i]);
 frame[5*i+4]=halfbits(fminf(1,sqrtf(x*x+y*y)*.125f));
 for(int k=0;k<11;k++)prior[11*i+k]=halfbits(state[11*ids[i]+k]);
}
