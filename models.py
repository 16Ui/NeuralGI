import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# A-F use the same architecture with a fixed input mask. G separates lighting.
MASKS={'A':(), 'B':(3,4,5), 'C':(9,), 'D':(6,7,8), 'E':(3,4,5,9), 'F':tuple(range(3,10))}
def inputs(s,z,key):
    if key=='G':return torch.cat([s,z[...,None]*.1],-1)
    rgb=(s[...,:3]+s[...,3:6])*s[...,9:]
    if key in ('CNN','Residual'):return rgb
    x=torch.cat([rgb,s[...,6:],z[...,None]*.1],-1)
    if key in MASKS and key!='F':
        x[...,[j for j in range(3,10) if j not in MASKS[key]]]=0
    return x

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.ReLU())

class Denoiser(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        self.simple=key in ('CNN','Residual')
        cin=3 if self.simple else 13 if key=='G' else 10
        out=6 if key=='G' else 3
        n=24 if key=='UNet' else 8 if not self.simple else 16
        self.enc=block(cin,n)
        if self.simple:
            self.mid=block(n,n)
        else:
            self.down=block(n,2*n)
            self.mid=block(2*n,4*n)
            self.up=block(6*n,2*n)
            self.dec=block(3*n,n)
        self.head=nn.Conv2d(n,out,3,padding=1)
    def forward(self,x):
        x=x.permute(0,3,1,2)
        a=self.enc(x)
        if self.simple:
            z=self.mid(a)
        else:
            b=self.down(F.avg_pool2d(a,2))
            c=self.mid(F.avg_pool2d(b,2))
            d=self.up(torch.cat((F.interpolate(c,scale_factor=2),b),1))
            z=self.dec(torch.cat((F.interpolate(d,scale_factor=2),a),1))
        y=self.head(z)
        if self.key in ('Residual','LiteResidual'):y=y+x[:,:3]
        return y.permute(0,2,3,1)

def trained(key):
    net=Denoiser(key)
    net.load_state_dict(torch.load(ROOT/'Weights'/f'{key}.pt',weights_only=True,map_location='cpu'))
    return net.eval()
