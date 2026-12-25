import torch
from torch import nn
from temporal import warp

def initial6(rgb):
    l=rgb.mean(-1,True)
    return torch.cat([rgb,l,l*l,torch.ones_like(l)],-1)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(8,8),nn.ReLU(),nn.Linear(8,1))
    def forward(self,rgb,state,z,z0,n,n0,params):
        ids,v,flow=params
        hist=warp(state,ids)
        old,mu,sq,age=hist.split([3,1,1,1],-1)
        l=rgb.mean(-1,True)
        var=(sq-mu.square()).clamp_min(0)
        x=torch.cat([(old-rgb).abs().mean(-1,True)*10,(l-mu).abs()*10,
            var.detach().sqrt()*10,age/12,flow.norm(dim=-1,keepdim=True)*.25,
            (1-(n*warp(n0,ids)).sum(-1,True))*60,
            (z-warp(z0[...,None],ids)[...,0]).abs()[...,None]*10,l],-1).clamp(0,3)
        alpha=self.layers(x).sigmoid()*v
        w=age/(age+1)*v
        return torch.cat([rgb+(old-rgb)*alpha,l+(mu-l)*w,l*l+(sq-l*l)*w,(age*v+1).clamp_max(12)],-1)
