"""Small PyTorch helpers shared by the example notebooks.

From a notebook inside a topic folder (for example "1. MLP/"):

    import sys, pathlib
    sys.path.append(str(pathlib.Path.cwd().parents[0]))
    from torch_common import *

Training loops stay in the notebooks on purpose: they are the part that
differs from the Keras version.

Run `python torch_common.py` for a smoke test (needs torch installed).
Device priority: CUDA -> Intel GPU (XPU) -> CPU.
"""

import random

import numpy as np
import torch
from torch.utils.data import Dataset


def get_device(device=None):
    """Pick cuda, then Intel GPU (xpu), then cpu.

    Pass device="xpu" to force an Intel GPU, or "cuda"/"cpu".
    """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


class NumpyImageDataset(Dataset):
    """Wrap numpy image arrays for PyTorch.

    Accepts HWC / NHWC / NTHWC numpy arrays and converts them to
    CHW / NCHW / NTCHW (PyTorch's channel-first layout).

    task="classification": one-hot labels become class indices (long).
    task="regression": labels become float32 with shape (N, 1).
    """

    def __init__(self, x, y, task="classification", transform=None, normalize=False):
        # np.rot90/transpose produce negative strides; torch.as_tensor rejects them.
        x = torch.as_tensor(np.ascontiguousarray(np.asarray(x)))
        if x.ndim == 3:                                  # (N,H,W)
            x = x.unsqueeze(1)
        elif x.ndim == 4:                                # (N,H,W,C)
            x = x.permute(0, 3, 1, 2)
        elif x.ndim == 5:                                # (N,T,H,W,C)
            x = x.permute(0, 1, 4, 2, 3)
        self.x = x.float()
        if normalize:
            self.x = self.x / 255.0

        y = torch.as_tensor(np.ascontiguousarray(np.asarray(y)))
        if task == "classification":
            if y.ndim == 2 and y.size(1) > 1:
                y = y.argmax(1)
            self.y = y.long()
        else:
            self.y = y.float().reshape(-1, 1)

        self.transform = transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[i]


if __name__ == "__main__":
    set_seed(0)
    device = get_device()

    x = np.random.randint(0, 256, (32, 8, 8, 3), dtype=np.uint8)
    y = np.eye(2, dtype=np.float32)[np.random.randint(0, 2, 32)]
    ds = NumpyImageDataset(x, y, task="classification", normalize=True)
    assert ds.x.shape == (32, 3, 8, 8), ds.x.shape
    assert ds.y.dtype == torch.long and tuple(ds.y.shape) == (32,)
    assert float(ds.x.max()) <= 1.0

    xr = np.random.rand(16, 4, 4, 1).astype("float32")
    yr = np.random.rand(16).astype("float32")
    dsr = NumpyImageDataset(xr, yr, task="regression")
    assert dsr.x.shape == (16, 1, 4, 4) and dsr.y.shape == (16, 1)

    print("cuda:", torch.cuda.is_available(),
          "xpu:", hasattr(torch, "xpu") and torch.xpu.is_available())
    assert get_device("xpu").type == "xpu"
    print("torch_common smoke test passed on", device)
