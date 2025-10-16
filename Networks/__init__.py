"""Network factory for training/eval entrypoints.

Provides `model_generator(method: str, device: str)` returning a tuple
  (model, opt) where `model` is a torch.nn.Module and `opt` is a simple
  options namespace exposing fields consumed by the loaders/trainers.

This implementation currently routes all methods to the CaFormer model
and prepares minimal options compatible with the existing code.
"""

from types import SimpleNamespace
from typing import Tuple
import os
import numpy as np
import torch

try:
    # CaFormer backbone
    from .CaFormer.net import CaFormer
except Exception as e:
    CaFormer = None  # Will assert later in model_generator


def _ensure_device(model: torch.nn.Module, device: str) -> torch.nn.Module:
    """Move model to target device.

    Supports explicit device strings like 'cuda:0'. Falls back to CPU if CUDA
    is not available.
    """
    dev = (device or "").lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        try:
            if ":" in dev:
                idx = int(dev.split(":")[1])
                return model.to(torch.device("cuda", idx))
            return model.cuda()
        except Exception:
            return model.cuda()
    if dev.startswith("cpu"):
        return model.cpu()
    return model


def _attach_equip_stub(model: torch.nn.Module) -> None:
    """Attach a no-op `equip` method to avoid AttributeError in pipelines
    that expect it. Stores inputs for potential future use.
    """

    def equip(srf, sp_matrix):
        try:
            model._srf = np.array(srf)
            model._sp_matrix = np.array(sp_matrix)
        except Exception:
            pass
        return model

    if not hasattr(model, "equip"):
        setattr(model, "equip", equip)


def model_generator(method: str, device: str = "cuda") -> Tuple[torch.nn.Module, SimpleNamespace]:
    """Create model + options namespace used by training scripts.

    Args:
        method: Model name; currently ignored and CaFormer is used.
        device: Target device string, e.g. 'cuda' or 'cpu'.

    Returns:
        (model, opt) where `opt` exposes at least: sf, msi_channel,
        hsi_channel, patch_size, srfpath.
    """

    if CaFormer is None:
        raise ImportError("CaFormer backbone is not available under Networks/CaFormer/net.py")

    # Minimal options required by existing code
    opt = SimpleNamespace()
    opt.sf = 32
    opt.msi_channel = 3
    opt.hsi_channel = 31
    opt.patch_size = 512
    opt.srfpath = os.path.join('Dataloader_tool', 'srflib', 'NikonD700.npy')

    # Instantiate CaFormer
    model = CaFormer(sf=opt.sf, out_c=opt.msi_channel, in_c=opt.hsi_channel, n_feat=64, nums_stages=5, n_depth=3)
    model = _ensure_device(model, device)
    _attach_equip_stub(model)
    return model, opt
