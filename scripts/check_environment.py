from pathlib import Path
import torch
import torchvision
print('Python environment ready')
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:',
        torch.cuda.get_device_name(0),
        'VRAM GiB:',
        round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
        2))
