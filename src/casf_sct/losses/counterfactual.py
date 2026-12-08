from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def preserve_batchnorm_stats(model: nn.Module):
    """Keep all BatchNorm layers in train() mode (batch stats + exact scale-invariance
    during backward) while setting track_running_stats=False so clean running_mean,
    running_var, and num_batches_tracked buffers are strictly untouched."""
    saved = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
            saved.append((m, m.track_running_stats))
            m.track_running_stats = False
    try:
        yield
    finally:
        for m, trs in saved:
            m.track_running_stats = trs


@torch.no_grad()
def synthesize_counterfactual_mri(x, in_grid, q_scale=0.677571, z_extra=None, generator=None):
    """Smooth multiplicative receive field and Rician magnitude noise."""
    device = x.device
    B, _, H, W = x.shape
    q = float(q_scale)

    # 1. Smooth 2D receive B1 field (~64 mm grid -> bicubic smooth 60-100mm wavelength)
    coarse = torch.randn((B, 1, 5, 5), device=device, dtype=torch.float32, generator=generator)
    smooth = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)
    smooth = smooth - smooth.mean(dim=(-2, -1), keepdim=True)
    max_abs = smooth.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    amp = 0.04 + 0.16 * torch.rand((B, 1, 1, 1), device=device, dtype=torch.float32, generator=generator)
    b_field = torch.exp((smooth / max_abs) * amp)  # |log b| <= 0.20
    # Reserve three acquisition draws before sampling the noise scale.
    for _ in range(3):
        torch.rand((B, 1, 1, 1), device=device, dtype=torch.float32, generator=generator)
    # 3. Rician magnitude noise sigma ~ U(0, 0.10 * q)
    sigma = 0.10 * q * torch.rand((B, 1, 1, 1), device=device, dtype=torch.float32, generator=generator)

    def _apply_rician(arr: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
        af = arr.float()
        s_a = af
        mag = torch.sqrt((b_field * s_a + sigma * e1).square() + (sigma * e2).square() + 1e-12)
        return torch.where(in_grid, mag, 0.0).to(arr.dtype)

    e1_x = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
    e2_x = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
    if z_extra is not None:
        e1_z = torch.randn(z_extra.shape, device=device, dtype=torch.float32, generator=generator)
        e2_z = torch.randn(z_extra.shape, device=device, dtype=torch.float32, generator=generator)
    else:
        e1_z = e2_z = None
    return _apply_rician(x, e1_x, e2_x), (None if z_extra is None else _apply_rician(z_extra, e1_z, e2_z))


class CounterfactualAcquisitionSampler:
    def __init__(self, seed=42, device="cpu"):
        self.generator = torch.Generator(device=device).manual_seed(seed + 7919)

    def select(self, x):
        return torch.randperm(len(x), device=x.device, generator=self.generator)[:4]
