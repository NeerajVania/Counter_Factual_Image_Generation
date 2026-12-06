"""Pre-download the LPIPS/VGG16 weights on the LOGIN node.

The VAE criterion is 'VAE_LPIPS', so AutoencoderWrapper builds
lpips.LPIPS(net='vgg'), which pulls torchvision's VGG16 weights from
download.pytorch.org on first use. Outbound internet is confirmed working on the
master node but NOT verified on the GPU compute nodes, and a job that dies on a
failed download 30 seconds in wastes a queue slot. Caching here makes the
training job independent of compute-node connectivity.

Run once:  python hpc/prefetch_weights.py
"""

import os

os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))

import torch
import lpips

print("TORCH_HOME =", os.environ["TORCH_HOME"])
print("downloading LPIPS(net='vgg') ...")
fn = lpips.LPIPS(net="vgg")
print("ok")

# Exercise it once so any lazily-fetched piece is also cached.
a = torch.rand(1, 3, 64, 64) * 2 - 1
b = torch.rand(1, 3, 64, 64) * 2 - 1
print("forward check:", float(fn(a, b).mean()))
print("cached under:", os.environ["TORCH_HOME"])
