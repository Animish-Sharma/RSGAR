import sys, time, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch, torchvision
torch.set_num_threads(4)
torch.set_grad_enabled(False)
print('python', sys.version.split()[0])
print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda_build', torch.version.cuda)
print('cuda_available', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA not available'
dev = torch.device('cuda')
print('device', torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print('vram_free_mb', free // 2**20, 'vram_total_mb', total // 2**20)
a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
b = a @ a
torch.cuda.synchronize()
t = time.time()
for _ in range(50): b = a @ a
torch.cuda.synchronize()
print('fp16_matmul_2048_x50_seconds', round(time.time() - t, 4))
conv = torch.nn.Conv2d(32, 32, 3, padding=1).to(dev).half()
x = torch.randn(4, 32, 256, 256, device=dev, dtype=torch.float16)
y = conv(x)
torch.cuda.synchronize()
t = time.time()
for _ in range(50): y = conv(x)
torch.cuda.synchronize()
print('fp16_conv3x3_32ch_4x256x256_x50_seconds', round(time.time() - t, 4))
print('peak_vram_allocated_mb', torch.cuda.max_memory_allocated() // 2**20)
import rsgar
print('import_rsgar_ok', rsgar.__file__)
