from core import *
from PIL import Image
from models import trained,inputs
from temporal import mapping,warp,initial,Temporal

def svgf(raw,s,old,params):
    h,w=s.shape[:2]
    rgb=s[...,:3]+s[...,3:6]
    lum=rgb@rgb.new_tensor([.2126,.7152,.0722])
    m=torch.cat([rgb,lum[...,None],lum.square()[...,None]],-1)
    count=torch.ones_like(lum[...,None])
    if old is not None and params is not None:
        ids,valid,_=params
        history=warp(old,ids)
        count=(1+valid*history[...,5:]).clamp_max(12)
        m=history[...,:5].lerp(m,count.reciprocal())
    var=(m[...,4:5]-m[...,3:4].square()).clamp_min(0)
    v=torch.cat([m[...,:3],torch.where(count<3,.1,var)],-1).contiguous()
    for step in (1,2,4):
        out=torch.empty_like(v)
        launch('atrous',h*w,raw,v,out,w,h,step)
        v=out
    return v[...,:3]*s[...,9:],torch.cat([m,count],-1)

def display(rgb):
    x=rgb.clamp_min(0)*1.35
    return (x/(1+x)).pow(1/2.2)

def image(rgb):
    return Image.fromarray((rgb.clamp(0,1)*255+.5).byte().cpu().numpy())

def integrate(pair,albedo):
    return (pair[...,:3]+pair[...,3:6])*albedo

class Pipeline:
    def __init__(self,backend='Torch',recurrent=False):
        self.net=load()
        self.optimized=False
        self.delta_net=None
        self.extra={}
        self.recurrent=recurrent
        self.gru=None
        self.select(backend)
        self.timer=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
        self.seed=200000

    def select(self,name):
        if name=='TensorRT' and not (ROOT/'denoiser'/'packed.plan').is_file():
            raise FileNotFoundError('Build the inference engine with python -m denoiser.build')
        if name not in ('Torch','TensorRT') and name not in self.extra:
            self.extra[name]=trained(name).cuda().half().to(memory_format=torch.channels_last)
        self.backend=name
        self.reset()

    @property
    def use_fast(self):
        return self.optimized and self.backend=='TensorRT' and not self.recurrent

    def close(self):
        if self.delta_net is not None:
            self.delta_net.close()
            self.delta_net=None

    def reset(self):
        self.fast=None
        self.old=None
        self.state=self.moments=self.previous=None
        self.settings=None
        self.count=0
        self.key=None

    @torch.inference_mode()
    def frame(self,w,pose,temporal=True,reference=False,spp=1,aux=False):
        h=w*9//16
        settings=(w,spp,temporal,self.recurrent,self.use_fast)
        if self.settings!=settings:
            self.reset()
            self.settings=settings
        if self.use_fast and self.fast is None:
            from denoiser.reconstruction import Reconstruction,Student
            if self.delta_net is None:
                self.delta_net=Student()
            self.fast=Reconstruction(w,h)
        self.seed+=1
        event=self.timer
        cam=camera(*pose)
        event[0].record()
        raw=render(w,h,spp,self.seed,cam)
        s,z=unpack(raw,h,w)
        albedo=s[...,9:]
        event[1].record()
        x=self.fast.features(raw) if self.fast else features(raw,h,w)
        event[2].record()
        if self.fast:
            y=self.delta_net(x)
        elif self.backend in self.extra:
            src=inputs(s,z,self.backend)[None].half()
            pred=self.extra[self.backend](src)[0].float().clamp_min(0)
            pair=pred if self.backend=='G' else None
        else:
            # Explicit history and ConvGRU use the PyTorch spatial baseline.
            pair=self.net(x.half())[0].float()
        event[3].record()
        if self.fast:
            single=self.fast.compose(y,raw)
            pair=y[0]
        else:
            single=integrate(pair,albedo) if pair is not None else pred
        result=single.contiguous()
        mask=torch.zeros_like(z)
        params=None
        if self.fast and (temporal or aux):
            from denoiser.reconstruction import mapping14
            prior,last=self.previous if self.previous is not None else (raw,cam)
            if aux:
                params=mapping14(raw,prior,cam,last,w,h)
                if self.previous is None:params[1].zero_()
            if temporal:
                result=self.fast.fused(raw,prior,cam,last,self.previous is None)
                mask=self.fast.mask
        elif self.previous is not None and (aux or self.recurrent and temporal):
            params=mapping(raw,self.previous[0],cam,self.previous[1],w,h)
        if temporal and self.recurrent:
            if self.gru is None:
                self.gru=Temporal().cuda().eval()
                self.gru.load_state_dict(torch.load(ROOT/'Weights/temporal.pt',weights_only=True))
            if self.state is None:
                self.state=initial(single)
            else:
                self.state,mask=self.gru(single,self.state,*params)
                result=self.state[...,:3]
        elif temporal and not self.fast and self.old is not None:
            prev,old,last=self.old
            result=torch.empty_like(single,memory_format=torch.contiguous_format)
            launch('history',w*h,raw,prev,single.contiguous(),old,result,mask,cam,last,w,h)
        self.old=(raw,result,cam) if temporal and not self.recurrent and not self.fast else None
        self.previous=(raw,cam)
        event[4].record()
        if pair is None:pair=s[...,:6]
        views={'raw':integrate(s,albedo),'spatial':single,'neural':result,
               'bilateral':integrate(x[0,...,:6] if self.fast else x[0,...,6:12],albedo),
               'indirect':pair[...,3:]*albedo,'direct':pair[...,:3]*albedo,
               'normal':s[...,6:9]*.5+.5,'albedo':albedo,
               'depth':(z[...,None]/10).expand(-1,-1,3),
               'history':mask[...,None]*mask.new_tensor([.22,.94,.8])}
        if aux:
            views['svgf'],self.moments=svgf(raw,s,self.moments,params)
            flow=params[2] if params is not None else z.new_zeros((h,w,2))
            views['motion']=torch.cat([.5+flow*.04,flow.norm(dim=-1,keepdim=True)*.1],-1)
        else:self.moments=None
        if reference:
            key=(w,*pose)
            if self.key!=key:
                self.key=key
                self.count=0
            if self.count<512:
                ref=unpack(render(w,h,8,self.seed+900000,cam),h,w)[0]
                val=integrate(ref,albedo)
                self.count+=8
                self.ref=val if self.count==8 else self.ref.lerp_(val,8/self.count)
            views['reference']=self.ref
            err=(display(self.ref)-display(result)).abs().mean(-1)
            views['error']=torch.stack([err*12,err*4,err*.8],-1)
        event[5].record()
        return views

    def timing(self):
        self.timer[-1].synchronize()
        return [a.elapsed_time(b) for a,b in zip(self.timer,self.timer[1:])]

def mapped(views,key):
    return views[key] if key in ('normal','history','depth','error','motion') else display(views[key])
