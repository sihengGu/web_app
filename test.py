import torch
if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"GPU Name: {device_name}")
    print(f"Compute Capability (算力): {capability}")
    print(f"PyTorch CUDA Version: {torch.version.cuda}")
else:
    print("PyTorch 未检测到可用的 CUDA 设备。")