struct V{
 float x,y,z;
 __device__ V(float a=0):x(a),y(a),z(a){}
 __device__ V(float a,float b,float c):x(a),y(b),z(c){}
 __device__ V operator+(V a)const{return V(x+a.x,y+a.y,z+a.z);}
 __device__ V operator-(V a)const{return V(x-a.x,y-a.y,z-a.z);}
 __device__ V operator*(V a)const{return V(x*a.x,y*a.y,z*a.z);}
 __device__ V operator/(V a)const{return V(x/a.x,y/a.y,z/a.z);}
};
__device__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V unit(V a){return a*rsqrtf(dot(a,a));}
__device__ V cross(V a,V b){return V(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ float rnd(unsigned& s){s^=s<<13;s^=s>>17;s^=s<<5;return (s>>8)*5.96046448e-8f;}
struct Hit{
 float t=100; V n,a;
 __device__ void ball(V o,V d,V c,float r,V color){
  V v=c-o; float b=dot(v,d),q=b*b-dot(v,v)+r*r;
  if(q<=0)return;
  float k=b-sqrtf(q);
  if(k>.0001f && k<t){t=k;n=unit(d*k-v);a=color;}
 }
 __device__ void box(V o,V inv,V c,V r,V color){
  V p=(c-o)*inv,h=r*V(fabsf(inv.x),fabsf(inv.y),fabsf(inv.z));
  V l=p-h,u=p+h;
  float k=fmaxf(l.x,fmaxf(l.y,l.z));
  if(k>.0001f && k<t && k<fminf(u.x,fminf(u.y,u.z))){
   t=k;a=color;
   n=k==l.x?V(-copysignf(1,inv.x),0,0):k==l.y?V(0,-copysignf(1,inv.y),0):V(0,0,-copysignf(1,inv.z));
  }
 }
};
__device__ Hit trace(V o,V d,float motion,int layout){
 Hit h;V inv=V(1)/d;
 V cream(.81,.76,.64),blue(.055,.31,.38),red(.83,.17,.065);
 if(layout%2){V tmp=blue;blue=red;red=tmp;}
 h.box(o,inv,V(0,-.1,0),V(5,.1,7),.71);
 h.box(o,inv,V(0,4.6,0),V(5,.1,7),.8);
 h.box(o,inv,V(-4.1,2,0),V(.1,3,6),red);
 h.box(o,inv,V(4.1,2,0),V(.1,3,6),blue);
 h.box(o,inv,V(0,2,-3.1),V(5,3,.1),cream);
 h.box(o,inv,V(0,2,6.1),V(5,3,.1),.57);
 if(layout==4){
  h.box(o,inv,V(-1.45,1.52,-.93),V(1.02,1.52,1.03),.77);
  h.box(o,inv,V(1.42,.76,.77),V(.97,.76,.96),.77);
  return h;
 }
 for(int i=0;i<7;i++)h.box(o,inv,V(1.58f+.35f*i,2.25,-2.91),V(.062,2.25,.15),blue);
 h.box(o,inv,V(-2.67,1.29,-1.87),V(.93,1.29,.81),cream);
 h.box(o,inv,V(-2.67,2.61,-1.87),V(.97,.04,.85),.14);
 h.ball(o,d,V(-2.67,3.24,-1.87),.59,red);
 h.box(o,inv,V(-.62,.44,-.65),V(1.09,.44,1.03),blue);
 h.ball(o,d,V(-.62,1.94,-.65),1.06,cream);
 h.box(o,inv,V(2.45,.72,-1.34),V(.92,.72,.87),.8);
 h.ball(o,d,V(2.45,2.17,-1.34),.73,blue);
 h.ball(o,d,V(1.13f+motion,.64,1.06),.64,red);
 h.ball(o,d,V(-1.79,.38,1.63),.38,V(.97,.55,.10));
 if(layout>=2)h.box(o,inv,V(-2.95,.67,1),V(.55,.67,.57),blue);
 return h;
}
// Uniform rectangular emitter sampling, Lambertian BRDF without primary albedo.
__device__ V direct(V p,V n,float light,float m,int l,unsigned& seed){
 V delta=V(light+2.6f*(rnd(seed)-.5f),4.47f,1.1f+2.2f*(rnd(seed)-.5f))-p;
 float r2=dot(delta,delta),r=sqrtf(r2); V d=delta/r;
 float cosine=dot(n,d);
 if(d.y<=0 || cosine<=0 || trace(p,d,m,l).t<r)return 0;
 return V(1,.955,.89)*(27.3f*cosine*d.y/r2);
}
extern "C" __global__ void render(float* out,int w,int h,int spp,unsigned seed,float* cam){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 seed=(i+1)*2654435761u ^ (seed*2246822519u);if(!seed)seed=71u;
 rnd(seed);rnd(seed);
 V o=*(V*)cam,f=*((V*)cam+1),right=*((V*)cam+2),up=cross(right,f);
 V d=unit(f+(right*(i%w+.5f-w*.5f)+up*(h*.5f-i/w))*(.86f/h));
 float m=cam[10];int l=(int)cam[11];
 Hit hit=trace(o,d,m,l);V n=hit.n,p=o+d*hit.t+n*.0005f;
 V u=unit(cross(n,fabsf(n.y)<.99f?V(0,1,0):V(1,0,0))),v=cross(n,u);
 V a,b;
 for(int j=0;j<spp;j++){
  a=a+direct(p,n,cam[9],m,l,seed);
  float phi=6.283185f*rnd(seed),r=rnd(seed);
  V ray=(u*cosf(phi)+v*sinf(phi))*sqrtf(r)+n*sqrtf(1-r);
  Hit g=trace(p,ray,m,l);
  if(g.t<99)b=b+g.a*direct(p+ray*g.t+g.n*.0005f,g.n,cam[9],m,l,seed);
 }
 V* pixel=(V*)(out+12*i);
 pixel[0]=a/spp;pixel[1]=b/spp;pixel[2]=n;pixel[3]=hit.a;
 out[w*h*12+i]=hit.t;
}
__device__ float weight(V n,V other,float z,float depth,float scale){
 return __expf(-fabsf(z-depth)*scale-36*(1-fminf(1,dot(n,other))));
}
extern "C" __global__ void features(float* raw,float* x,int w,int h){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 V* s=(V*)raw;float* dep=raw+12*w*h;
 V* dst=(V*)(x+i*32);
 dst[0]=s[4*i];dst[1]=s[4*i+1];
 for(int pass=0;pass<3;pass++){
  V a,b;float sum=0;int step=1<<pass;
  for(int y=-3;y<=3;y++)for(int k=-3;k<=3;k++){
   int j=min(h-1,max(0,i/w+y*step))*w+min(w-1,max(0,i%w+k*step));
   float t=weight(s[4*i+2],s[4*j+2],dep[i],dep[j],10.f/step)*__expf(-.16f*(k*k+y*y));
   a=a+s[4*j]*t;b=b+s[4*j+1]*t;sum+=t;
  }
  dst[2+2*pass]=a/sum;dst[3+2*pass]=b/sum;
 }
 dst[8]=s[4*i+2];dst[9]=s[4*i+3];
 x[32*i+30]=dep[i]*.1f;x[32*i+31]=1;
}

// Gather only history that projects to a compatible surface in the previous frame.
extern "C" __global__ void history(float* raw,float* prev,V* now,V* old,V* out,float* mask,float* cam,float* last,int w,int h){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 V o=*(V*)cam,f=((V*)cam)[1],r=((V*)cam)[2];
 V d=unit(f+(r*(i%w+.5f-w*.5f)+cross(r,f)*(h*.5f-i/w))*(.86f/h));
 V v=o+d*raw[12*w*h+i]-*(V*)last;
 V a=((V*)last)[1],b=((V*)last)[2];
 float depth=dot(v,a);
 mask[i]=0;out[i]=now[i];
 if(depth<=.01f || cam[11]!=last[11])return;
 float scale=h/(.86f*depth);
 int x=__float2int_rd(dot(v,b)*scale+w*.5f),y=__float2int_rd(h*.5f-dot(v,cross(b,a))*scale);
 if(x<0||x>=w||y<0||y>=h)return;
 int j=y*w+x;
 V n=((V*)raw)[4*i+2],pn=((V*)prev)[4*j+2];
 if(fabsf(prev[12*w*h+j]-sqrtf(dot(v,v)))>.045f||dot(n,pn)<.985f)return;
 V diff=now[i]-old[j];
 V shift=o-*(V*)last, rotation=f-a;
 float travel=sqrtf(dot(shift,shift)), turn=sqrtf(dot(rotation,rotation));
 float object=fabsf(cam[10]-last[10]), light=fabsf(cam[9]-last[9]);
 if(travel>.65f || turn>.32f || object>.4f || light>.6f)return;
 float cap=(travel>.0001f || turn>.0001f)?.46f:.90f;
 if(object>.0001f)cap=.23f;
 float t=cap*__expf(-4*light-2*object-(cap<.9f?10.f:1.6f)*dot(diff,diff));
 mask[i]=t;out[i]=now[i]*(1-t)+old[j]*t;
}

// Map the current surface to previous pixels. The orange ball translates along X.
extern "C" __global__ void correspondence(float* raw,float* prev,float* cam,float* last,int w,int h,int* ids,float* valid,float* motion){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 ids[i]=0;valid[i]=0;motion[2*i]=motion[2*i+1]=0;
 V o=*(V*)cam,f=((V*)cam)[1],r=((V*)cam)[2];
 V d=unit(f+(r*(i%w+.5f-w*.5f)+cross(r,f)*(h*.5f-i/w))*(.86f/h));
 V p=o+d*raw[12*w*h+i],c=p-V(1.13f+cam[10],.64,1.06);
 if(fabsf(dot(c,c)-.4096f)<.00025f)p.x+=last[10]-cam[10];
 V v=p-*(V*)last,a=((V*)last)[1],b=((V*)last)[2];
 if(dot(v,a)<.01f)return;
 float scale=h/(.86f*dot(v,a)),x=dot(v,b)*scale+w*.5f,y=h*.5f-dot(v,cross(b,a))*scale;
 motion[2*i]=x-(i%w+.5f);motion[2*i+1]=y-(i/w+.5f);
 V delta=o-*(V*)last;
 if(x<0||x>=w||y<0||y>=h||dot(delta,delta)>.4225f||dot(a,f)<.949f||
    fabsf(cam[9]-last[9])>.6f||fabsf(cam[10]-last[10])>.4f||cam[11]!=last[11])return;
 int j=int(y)*w+int(x);
 if(fabsf(prev[12*w*h+j]-sqrtf(dot(v,v)))>.045f||dot(((V*)raw)[4*i+2],((V*)prev)[4*j+2])<.985f)return;
 ids[i]=j;valid[i]=1;
}
// Three dilated, edge-stopping passes. Variance is propagated with squared weights.
extern "C" __global__ void atrous(float* raw,float4* input,float4* output,int w,int h,int step){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=w*h)return;
 V* s=(V*)raw; float* z=raw+12*w*h;
 float4 a=input[i];V color;float sum=0,var=0;
 for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
   int j=min(h-1,max(0,i/w+y*step))*w+min(w-1,max(0,i%w+x*step));
   float4 b=input[j];
   float dl=fabsf(.2126f*(a.x-b.x)+.7152f*(a.y-b.y)+.0722f*(a.z-b.z));
   float t=weight(s[4*i+2],s[4*j+2],z[i],z[j],10.f/step)*
     __expf(-.45f*(x*x+y*y)-dl/(4*sqrtf(fmaxf(a.w,0.f))+.025f));
   color=color+V(b.x,b.y,b.z)*t;sum+=t;var+=b.w*t*t;
 }
 output[i]=make_float4(color.x/sum,color.y/sum,color.z/sum,var/(sum*sum));
}
