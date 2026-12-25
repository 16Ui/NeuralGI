"""Compile the compact spatial convolutions only; CUDA handles the residual."""
import sys
from pathlib import Path
dst=Path(__file__).resolve().parent
sys.path.insert(0,str(dst.parent))
from gpu_guard import trt,verify,require,disk
from core import torch,Net,load
import onnx

from denoiser.train import student
class Delta(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=student()
    def forward(self,x):
        return self.layers(x)

if __name__=='__main__':
    disk()
    net=Delta().cuda().half().eval()
    net.layers.load_state_dict(torch.load(dst/'spatial.pt',weights_only=True))
    path=dst/'delta.onnx'
    torch.onnx.export(net,(torch.zeros(1,16,270,480,device='cuda',dtype=torch.float16),),str(path),
        input_names=['features'],output_names=['pair'],dynamic_axes={k:{2:'height',3:'width'} for k in ('features','pair')},
        opset_version=17,dynamo=False)
    onnx.checker.check_model(str(path))
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger)
    config=builder.create_builder_config()
    config.builder_optimization_level=3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,256<<20)
    net=builder.create_network(0)
    parser=trt.OnnxParser(net,logger)
    if not parser.parse(path.read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    for t in (net.get_input(0),net.get_output(0)):
        t.allowed_formats=1<<int(trt.TensorFormat.HWC8)
    profile=builder.create_optimization_profile()
    profile.set_shape('features',(1,16,128,128),(1,16,1080,1920),(1,16,1080,1920))
    config.add_optimization_profile(profile)
    blob=builder.build_serialized_network(net,config)
    require(blob is not None)
    verify()
    (dst/'packed.plan').write_bytes(bytes(blob))
