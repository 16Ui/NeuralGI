import ctypes as C
import os
import shutil
import subprocess
from pathlib import Path
base=Path(__file__).resolve().parent

def require(x):
    if not x:raise SystemExit("GPU or disk check failed; abort")
def disk():require(shutil.disk_usage(base).free>25.2*2**30)
disk()
kernel=C.WinDLL('kernel32',use_last_error=True)
kernel.CreateMutexW.restype=C.c_void_p
lock=kernel.CreateMutexW(None,True,'Global\\NeuralGI_NVIDIA_exclusive')
require(lock and C.get_last_error()!=183)
def run(*a):return subprocess.check_output(a).decode(errors='replace').strip()
name='NVIDIA GeForce RTX 4060 Laptop GPU'
uid=os.environ.get('NEURALGI_GPU_UUID','').strip()
if not uid.startswith('GPU-'):
    raise SystemExit('Set NEURALGI_GPU_UUID to the intended NVIDIA device UUID before launch.')
row=run('nvidia-smi','--query-gpu=name,uuid,pci.bus_id,utilization.gpu,memory.free','--format=csv,noheader,nounits')
matches=[v.split(', ') for v in row.splitlines() if v.split(', ')[1]==uid]
require(len(matches)==1)
n,u,b,l,m=matches[0]
require(n==name and u==uid and int(l)<25 and int(m)>3200)
tasks=run('tasklist','/FO','CSV','/NH')
require(not any(s.lower().startswith(('"unrealeditor','"blender','"trtexec','"ffmpeg','"luma','"pythonw')) or (s.startswith('"python.exe"') and s.split('"')[3]!=str(os.getpid())) for s in tasks.splitlines()))
os.environ.update(CUDA_VISIBLE_DEVICES=uid,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_CACHE_DISABLE='1')
import torch
require(torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==name)
torch.cuda.set_device(0)
torch.cuda.init()
cu=C.WinDLL('nvcuda.dll')
bus=C.create_string_buffer(64)
require(cu.cuDeviceGetPCIBusId(bus,64,0)==0 and int(bus.value.split(b':')[0],16)==int(b.split(':')[0],16) and bus.value.decode().lower().split(':')[1:]==b.lower().split(':')[1:])
print('PyTorch CUDA:0',torch.cuda.get_device_name(0),bus.value,flush=True)
import tensorrt as trt
def verify():
    d=C.c_int(-1)
    require(cu.cuCtxGetDevice(C.byref(d))==0 and d.value==0)
    print('TensorRT',trt.__version__,'context',d.value,name,flush=True)
torch.empty(1,device='cuda')
verify()
