from core import *
import random
import torch.nn.functional as F
def mapping(raw,prev,cam,last,w,h):
    ids=torch.empty(h,w,dtype=torch.int32,device=device)
    valid=torch.empty(h,w,1,device=device)
    flow=torch.empty(h,w,2,device=device)
    launch('correspondence',w*h,raw,prev,cam,last,w,h,ids,valid,flow)
    return ids,valid,flow

def warp(x,ids):
    return x.reshape(-1,x.shape[-1])[ids]

class Temporal(nn.Module):
    """A convolutional GRU predicts the blend of spatial RGB and reprojected RGB."""
    def __init__(self):
        super().__init__()
        self.gates=nn.Conv2d(16,16,3,padding=1)
        self.candidate=nn.Conv2d(16,8,3,padding=1)
        self.confidence=nn.Conv2d(8,1,1)
    def forward(self,now,state,ids,valid,flow):
        prev=warp(state,ids)*valid
        old,h=prev[...,:3],prev[...,3:]
        x=torch.cat([now,(now-old).abs(),valid,flow.norm(dim=-1,keepdim=True).clamp_max(8)*.125],-1)
        inp=lambda z:z.permute(2,0,1)[None]
        x,h=inp(x),inp(h)
        r,u=self.gates(torch.cat([x,h],1)).sigmoid().chunk(2,1)
        candidate=self.candidate(torch.cat([x,r*h],1)).tanh()
        hidden=h*u+candidate*(1-u)
        alpha=self.confidence(hidden)[0,0].sigmoid().unsqueeze(-1)*valid
        result=now+(old-now)*alpha
        return torch.cat([result,hidden[0].permute(1,2,0)],-1),alpha[...,0]

def initial(rgb):
    return torch.cat([rgb,rgb.new_zeros((*rgb.shape[:2],8))],-1)

def train():
    from pipeline import integrate,display
    torch.manual_seed(16)
    rng=random.Random(16)
    net=load()
    w,h=160,96
    sequences=[]
    with torch.no_grad():
        for k in range(16):
            seq=[]
            for j in range(6):
                t=j*.04
                cam=camera(-1+k*.13+(t if k%4==1 else 0),2.03+k*.05,5.5,
                    .12-k*.014+(t if k%4==2 else 0),-.14,k*.22-1.7,2*t if k%4==3 else 0,k%2)
                raw=render(w,h,1,74000+k*6+j,cam)
                s,z=unpack(raw,h,w)
                x=integrate(net(features(raw,h,w).half())[0].float(),s[...,9:])
                ref=unpack(render(w,h,128,79000+6*k+j,cam),h,w)[0]
                target=integrate(ref,s[...,9:])
                seq.append((x,target,mapping(raw,prev,cam,last,w,h) if j else None))
                prev,last=raw,cam
            sequences.append(seq)
    model=Temporal().cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.004)
    for i in range(380):
        seq=rng.choice(sequences)
        state=initial(seq[0][0])
        residual=state[...,:3]-seq[0][1]
        loss=0.
        for x,target,params in seq[1:]:
            ids,valid,_=params
            state,_=model(x,state,*params)
            error=state[...,:3]-target
            # Penalize changes of prediction error on matching surfaces.
            loss=loss+error.abs().mean()+.25*((error-warp(residual,ids))*valid).abs().mean()
            residual=error
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%50==0:print(i,loss.item(),flush=True)
    assert torch.isfinite(loss)
    torch.save(model.state_dict(),ROOT/'Weights/temporal.pt')
if __name__=='__main__':train()
