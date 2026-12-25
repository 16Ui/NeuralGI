from pathlib import Path
import ctypes as C
import math
import numpy as np
import gpu_guard
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
torch.cuda.init()
device='cuda'
ptr=C.c_void_p
lib=Path(torch.__file__).parent/'lib'
nv=C.CDLL(str(next(p for p in lib.glob('nvrtc64*0.dll'))))
cu=C.WinDLL('nvcuda.dll')

def check(code):
    if code: raise RuntimeError(f'CUDA error {code}')

def compile_scene(source=None):
    prog=ptr()
    check(nv.nvrtcCreateProgram(C.byref(prog),source or (ROOT/'scene.cu').read_bytes(),b'scene.cu',0,None,None))
    arch=''.join(map(str,torch.cuda.get_device_capability()))
    args=(C.c_char_p*2)(b'--use_fast_math',f'--gpu-architecture=compute_{arch}'.encode())
    status=nv.nvrtcCompileProgram(prog,2,args)
    size=C.c_size_t()
    nv.nvrtcGetProgramLogSize(prog,C.byref(size))
    log=C.create_string_buffer(size.value)
    nv.nvrtcGetProgramLog(prog,log)
    if status: raise RuntimeError(log.value.decode())
    check(nv.nvrtcGetPTXSize(prog,C.byref(size)))
    data=C.create_string_buffer(size.value)
    check(nv.nvrtcGetPTX(prog,data))
    nv.nvrtcDestroyProgram(C.byref(prog))
    module=ptr()
    check(cu.cuModuleLoadData(C.byref(module),data))
    return module

torch.empty(1,device=device)
module=compile_scene()
kernels={}
def launch(name,n,*args):
    if name not in kernels:
        fn=ptr()
        check(cu.cuModuleGetFunction(C.byref(fn),module,name.encode()))
        kernels[name]=fn
    params=[ptr(a.data_ptr()) if isinstance(a,torch.Tensor) else C.c_int(a) for a in args]
    values=(ptr*len(params))(*[C.addressof(a) for a in params])
    stream=ptr(torch.cuda.current_stream().cuda_stream)
    check(cu.cuLaunchKernel(kernels[name],(n+127)//128,1,1,128,1,1,0,stream,values,None))

def camera(x=0,y=2.15,z=5.45,yaw=0,pitch=-.085,light=-1,m=0,layout=0):
    s,c=math.sin,math.cos
    return torch.tensor([x,y,z,s(yaw)*c(pitch),s(pitch),-c(yaw)*c(pitch),c(yaw),0,s(yaw),light,m,layout],device=device)

def render(w,h,spp,seed,cam):
    raw=torch.empty(w*h*13,device=device)
    launch('render',w*h,raw,w,h,spp,seed,cam)
    return raw

def unpack(raw,h,w):
    return raw[:w*h*12].view(h,w,12),raw[w*h*12:].view(h,w)

def features(raw,h,w):
    x=torch.empty((1,h,w,32),device=device)
    launch('features',w*h,raw,x,w,h)
    return x

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,16,3,padding=1),
            nn.ReLU(),nn.Conv2d(16,6,1))
    def forward(self,x):
        delta=self.layers(x.permute(0,3,1,2)).permute(0,2,3,1)
        return (x[...,6:12]*.5+x[...,12:18]*.3+x[...,18:24]*.2+delta).clamp_min(0)

def model():
    return Net().to(device,memory_format=torch.channels_last)

def load():
    net=model()
    net.load_state_dict(torch.load(ROOT/'model.pt',map_location=device,weights_only=True))
    return net.eval().half()
