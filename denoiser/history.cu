// Primary rays use integer row indices. Convert to pixel centers before flooring.
__device__ __forceinline__ void project14(int i,float* raw,float* prev,float* cam,float* last,int w,int h,int &id,float &valid,float &nx,float &ny){
 id=0;valid=nx=ny=0;
 V o=*(V*)cam,f=((V*)cam)[1],r=((V*)cam)[2];
 V d=unit(f+(r*(i%w+.5f-w*.5f)+cross(r,f)*(h*.5f-i/w))*(.86f/h));
 V p=o+d*raw[12*w*h+i],c=p-V(1.13f+cam[10],.64,1.06);
 if(fabsf(dot(c,c)-.4096f)<.00025f)p.x+=last[10]-cam[10];
 V v=p-*(V*)last,a=((V*)last)[1],b=((V*)last)[2];
 if(dot(v,a)<.01f)return;
 float scale=h/(.86f*dot(v,a)),x=dot(v,b)*scale+w*.5f,y=h*.5f+.5f-dot(v,cross(b,a))*scale;
 nx=x-(i%w+.5f);ny=y-(i/w+.5f);
 V delta=o-*(V*)last;
 if(x<0||x>=w||y<0||y>=h||dot(delta,delta)>.4225f||dot(a,f)<.949f||
    fabsf(cam[9]-last[9])>.6f||fabsf(cam[10]-last[10])>.4f||cam[11]!=last[11])return;
 int j=int(y)*w+int(x);
 if(fabsf(prev[12*w*h+j]-sqrtf(dot(v,v)))>.045f||dot(((V*)raw)[4*i+2],((V*)prev)[4*j+2])<.985f)return;
 id=j;valid=1;
}



__device__ __forceinline__ void blend14(int i,int n,V *rgb,float *raw,float *prior,int j,float valid,float nx,float ny,
 float *prev,float *next,V *out,float *weights,float *mask,float *cam,float *last){
 float* p=prev+6*j;float* dest=next+6*i;
 V a=rgb[i],b=*(V*)p,d=a-b;
 float l=(a.x+a.y+a.z)/3,mu=p[3],sq=p[4],age=p[5];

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
 float w=valid*age/(age+1);
 // Increase accumulation for persistent, stationary samples. Reprojection
 // validity is still a hard gate. Suppress stale history across radiance jumps.
 float speed2=nx*nx+ny*ny;
 float dynamic=fminf(1.f,120.f*(fabsf(cam[9]-last[9])+fabsf(cam[10]-last[10])));
 float stable=__expf(-speed2*4.f)*(1.f-dynamic);
 float learned=1.f/(1.f+__expf(-logit));
 float energy=dot(d,d);
 float confidence=__expf(-1.5f*energy);
 float accumulation=(.79f+.13f*fminf(1.f,age*.5f))*__expf(-1.05f*energy);
 float moving=learned+(.15f+.23f*speed2/(1.f+speed2)*__expf(-10.f*energy/(.05f+l*l+mu*mu)))*(1.f-learned)*confidence;
 // A lighting or geometry change can affect static receivers too.
 float reject=dynamic*fminf(1.f,2.9f*energy/(.11f+l*l+mu*mu));
 // Fast emitter motion can sweep a shadow over stationary geometry.
 // Reduce the weight smoothly where the radiance disagrees with history.
 float dl=cam[9]-last[9];
 float relative=energy/(.03f+l*l+mu*mu);
 float lightTrust=__expf(-18.f*dl*dl*relative/(.08f+relative));
 moving*=(1.f-.85f*reject)*lightTrust;
 float alpha=valid*(moving+stable*fmaxf(0.f,accumulation-moving));
 mask[i]=alpha;
 out[i]=a+(b-a)*alpha;
 *(V*)dest=out[i];dest[3]=l+(mu-l)*w;dest[4]=l*l+(sq-l*l)*w;dest[5]=fminf(age*valid+1,12);
}


// Expose correspondence only when a diagnostic view or a validation metric needs it.
extern "C" __global__ void correspond14(float* raw,float* prev,float* cam,float* last,int w,int h,int* ids,float* valid,float* motion){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 int j;float v,x,y;
 project14(i,raw,prev,cam,last,w,h,j,v,x,y);
 ids[i]=j;valid[i]=v;motion[2*i]=x;motion[2*i+1]=y;
}
extern "C" __global__ void temporal14(int w,int h,V* rgb,float* raw,float* prior,float* prev,float* next,V* out,float* weights,float* mask,float* cam,float* last,int reset){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 int j;float v,x,y;
 project14(i,raw,prior,cam,last,w,h,j,v,x,y);
 blend14(i,w*h,rgb,raw,prior,j,reset?0.f:v,x,y,prev,next,out,weights,mask,cam,last);
}
