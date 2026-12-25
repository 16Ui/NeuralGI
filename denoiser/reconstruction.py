from pathlib import Path
import gpu_guard
import core
from core import torch, launch, device
ROOT=Path(__file__).resolve().parent
PREV=ROOT

def build():
    src='\n'.join(p.read_text(encoding='utf-8') for p in (ROOT.parent/'scene.cu',ROOT/'pack.cu',
                                           PREV/'gate.cu',ROOT/'filter.cu',ROOT/'history.cu'))
    mod=core.compile_scene(src.encode())
    for name in ('temporal14','correspond14','resolve14','wave1','wave2','wave4'):
        ptr=core.ptr()
        core.check(core.cu.cuModuleGetFunction(core.C.byref(ptr),mod,name.encode()))
        core.kernels[name]=ptr
    return mod

class Reconstruction:
    module=None
    def __init__(self,w,h):
        if Reconstruction.module is None: Reconstruction.module=build()
        self.w,self.h,self.n=w,h,w*h
        self.buffers=[torch.empty((h,w,8),device=device,dtype=torch.half) for _ in range(2)]
        self.a=torch.empty((1,h,w,16),device=device,dtype=torch.half)
        self.rgb=torch.empty((h,w,3),device=device)
        self.out=torch.empty_like(self.rgb)
        self.mask=torch.empty((h,w),device=device)
        self.state=torch.zeros((h,w,6),device=device)
        self.next=torch.empty_like(self.state)
        params=torch.load(PREV/'gate.pt',map_location=device,weights_only=True)
        self.weights=torch.cat([params['layers.'+key].flatten() for key in ('0.weight','0.bias','2.weight','2.bias')])
        assert self.weights.numel()==81
    def features(self,raw):
        w,h=self.w,self.h
        a,b=self.buffers
        for step in (1,2,4):
            launch('wave'+str(step),self.n,raw,a,b,self.a,w,h)
            a,b=b,a
        return self.a
    def compose(self,y,raw):
        launch('resolve14',self.n,self.n,y,raw,self.rgb,self.a)
        return self.rgb
    def fused(self,raw,prev,cam,last,reset):
        launch('temporal14',self.n,self.w,self.h,self.rgb,raw,prev,self.state,self.next,self.out,self.weights,self.mask,cam,last,int(reset))
        self.state,self.next=self.next,self.state
        return self.out

def mapping14(raw,prev,cam,last,w,h):
    ids=torch.empty(h,w,dtype=torch.int32,device=device)
    valid=torch.empty(h,w,1,device=device)
    flow=torch.empty(h,w,2,device=device)
    launch('correspond14',w*h,raw,prev,cam,last,w,h,ids,valid,flow)
    return ids,valid,flow

class Student:
    """One CUDA stream for the dynamic TensorRT plan and both custom kernels."""
    def __init__(self):
        trt=gpu_guard.trt
        self.log=trt.Logger(trt.Logger.WARNING)
        self.runtime=trt.Runtime(self.log)
        self.engine=self.runtime.deserialize_cuda_engine((ROOT/'packed.plan').read_bytes())
        self.ctx=self.engine.create_execution_context()
        self.shape=None
        gpu_guard.verify()

    def __call__(self,x):
        if x.shape!=self.shape:
            torch.cuda.synchronize()
            gpu_guard.require(self.ctx.set_input_shape('features',(1,16,*x.shape[1:3])))
            self.y=x.new_empty((*x.shape[:3],8))
            gpu_guard.require(tuple(self.ctx.get_tensor_shape('pair'))==(1,6,*x.shape[1:3]))
            gpu_guard.require(self.ctx.set_tensor_address('pair',self.y.data_ptr()))
            self.shape=x.shape
        gpu_guard.require(self.ctx.set_tensor_address('features',x.data_ptr()))
        gpu_guard.require(self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream))
        return self.y[...,:6]

    def close(self):
        torch.cuda.synchronize()
        self.ctx=self.engine=self.runtime=None
