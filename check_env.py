"""Run this first: python check_env.py
Verifies PyTorch, Apple-Silicon GPU (MPS) and the model libraries."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torchvision

print("torch        :", torch.__version__)
print("torchvision  :", torchvision.__version__)
print("MPS built    :", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    x = torch.randn(1024, 1024, device="mps")
    y = (x @ x).sum().item()
    print("MPS matmul OK:", round(y, 2))
else:
    print("!! MPS not available -> training will fall back to CPU (very slow).")
    print("   Make sure you use a native arm64 Python (python -c 'import platform;print(platform.machine())' -> arm64)")

try:
    import segmentation_models_pytorch as smp
    print("smp          :", smp.__version__)
except Exception as e:
    print("!! segmentation_models_pytorch import failed:", e)

try:
    import transformers
    print("transformers :", transformers.__version__)
except Exception as e:
    print("!! transformers import failed:", e)
