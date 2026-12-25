from pathlib import Path
import sys,random
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from gpu_guard import disk,verify
from core import *
from denoiser.reconstruction import Reconstruction

def student():
    return nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.ReLU(),
                         nn.Conv2d(16,16,3,padding=1),nn.ReLU(),
                         nn.Conv2d(16,6,1)).to(device,memory_format=torch.channels_last)

def augment():
    # Different analytic training geometry only. Never load either validation mesh.
    import core
    src=(ROOT/'scene.cu').read_text(encoding='utf-8')
    insert="""
 if(layout>=6){
   float s=layout*.63f;
   for(int q=0;q<5;q++){
      float t=s+q*2.16f;
      V center=V(-2.8f+1.32f*q,1.3f+.85f*sinf(t),.1f+1.3f*cosf(t));
      V paint=V(.46f+.38f*cosf(t),.52f+.38f*sinf(t),.58f+.29f*cosf(t*1.7f));
      h.box(o,inv,center,V(.16f+.12f*sinf(t),.42f,.34f),paint);
      h.ball(o,d,center+V(.13f,.76f,.32f),.32f,cream);
   }
 }
"""
    src=src.replace(' if(layout>=2)',insert+' if(layout>=2)')
    src=src.replace(' h.ball(o,d,V(-.62,1.94,-.65),1.06,cream);',' if(layout<6)h.ball(o,d,V(-.62,1.94,-.65),1.06,cream);')
    core.module=core.compile_scene(src.encode())
    core.kernels.clear()

def train():
    augment()
    torch.manual_seed(4123)
    rng=random.Random(4123)
    net=student()
    net[-1].weight.data.mul_(.01)
    net[-1].bias.data.zero_()
    net.load_state_dict(torch.load(folder/'spatial.pt',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00024)
    w,h=320,180
    data=[]
    u=rng.uniform
    sizes=(480,960,1440)
    for i in range(84):
        if i%28==0:
            W=sizes[i//28]
            H=W*9//16
            pipe=Reconstruction(W,H)
        if i%8==0:disk()
        x=u(-1.65,1.65)
        c=camera(x,u(1.4,3.3),u(4.35,5.8),-x*.19+u(-.16,.16),u(-.26,.04),u(-2.3,2.3),u(-.4,.9),i%3 if i%2==0 else 6+i)
        ref=sum(unpack(render(W,H,64,2910000+i*4+j,c),H,W)[0][...,:6] for j in range(4))/4
        raw=render(W,H,1,3010000+i,c)
        x0=pipe.features(raw)[0]
        y0=torch.cat([ref,unpack(raw,H,W)[0][...,9:]],-1).half()
        for k in range(5):
            r0,c0=rng.randrange(H-h+1),rng.randrange(W-w+1)
            data.append((i,x0[r0:r0+h,c0:c0+w].clone(),y0[r0:r0+h,c0:c0+w].clone()))
    train=[(x,y) for i,x,y in data if i%28<26]
    val=[(x,y) for i,x,y in data if i%28>=26]
    def loss(x,y):
        with torch.autocast('cuda',dtype=torch.float16):
            d=net(x.permute(0,3,1,2)).permute(0,2,3,1)
        pred=(d.float()+x[...,6:12]).clamp_min(0)
        # Train both irradiance components and their sum in a compressed domain.
        y,albedo=y[...,:6].float(),y[...,6:].float()
        err=pred-y
        total=lambda t:t[...,:3]+t[...,3:]
        def tone(t):
            v=total(t)*albedo*1.35
            return ((v+.0005)/(1+v)).pow(1/2.2)
        shade=tone(pred)-tone(y)
        return (err[:,3:-3,3:-3].square()+.0001).sqrt().mean()*.15+shade[:,3:-3,3:-3].square().mean()*25
    best=float('inf')
    for step in range(6001):
        if step in (3700,5200):opt.param_groups[0]['lr']*=.3
        if step%200==0:
            disk()
            with torch.no_grad():
                v=torch.stack([loss(a[None],b[None]) for a,b in val]).mean().item()
            print(step,v,flush=True)
            if v<best:
                torch.save(net.state_dict(),folder/'mixed.pt')
                best=v
        if step==6000:break
        crops=[]
        for a,b in rng.sample(train,6):
            r,c=rng.randrange(h-80),rng.randrange(w-80)
            crops.append((a[r:r+80,c:c+80],b[r:r+80,c:c+80]))
        opt.zero_grad(set_to_none=True)
        loss(*(torch.stack(t) for t in zip(*crops))).backward()
        opt.step()
    average(folder/"mixed.pt")
    verify()
def average(path):
    # Average two optima on the same fine-tuning trajectory across resolutions.
    initial=torch.load(folder/'spatial.pt',map_location='cpu',weights_only=True)
    mixed=torch.load(path,map_location='cpu',weights_only=True)
    torch.save({k:t.lerp(mixed[k],.5) for k,t in initial.items()},folder/'finetuned.pt')
if __name__=='__main__':
    train()
