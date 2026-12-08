"""Contrast-invariant & Axial-Slab Fusion Network."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .axial_context import LongRangeAxialContextEncoder
from .backbone import build_backbone, use_native_batchnorm
from .contrast_adapter import RelativeContrastAdapter
from .slab_fusion import DecoupledSlabFusionHead


@dataclass(frozen=True)
class CASFConfig:
    use_crca: bool = True
    use_lrac: bool = True
    use_dsrf: bool = True


def _initialize(seed, factory):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return factory()


def _add(feature, residual):
    if feature.shape[-2:] != residual.shape[-2:]:
        residual = F.interpolate(residual, size=feature.shape[-2:], mode='bilinear', align_corners=False)
    return feature + residual.to(feature.dtype)


class CASFNet(nn.Module):
    def __init__(self, config=CASFConfig(), encoder_weights=None):
        super().__init__()
        self.config = config
        self.backbone = build_backbone(encoder_weights)
        self.axial_context = _initialize(42011, lambda: use_native_batchnorm(LongRangeAxialContextEncoder())) if config.use_lrac else None
        self.contrast_adapter = _initialize(42017, lambda: RelativeContrastAdapter(tau=0.08130852)) if config.use_crca else None
        self.slab_fusion = _initialize(42041, DecoupledSlabFusionHead) if config.use_dsrf else None

    def forward(self, x, z_extra=None, in_grid=None, return_aux=False):
        enc = self.backbone.encoder
        if self.contrast_adapter is None and self.axial_context is None:
            features = enc(x)
        else:
            stem = next(enc.children())
            f1 = enc.relu(enc.bn1(stem(x)))
            if self.contrast_adapter is not None:
                d1, d2 = self.contrast_adapter(x, in_grid)
                f1 = _add(f1, d1)
            f2 = enc.layer1(enc.maxpool(f1))
            if self.contrast_adapter is not None:
                f2 = _add(f2, d2)
            if self.axial_context is not None:
                if z_extra is None:
                    raise ValueError('LRAC requires four axial context slices')
                f2 = self.axial_context(x[:, 2:3], z_extra, f2)
            f3 = enc.layer2(f2)
            f4 = enc.layer3(f3)
            features = [x, f1, f2, f3, f4, enc.layer4(f4)]
        decoded = self.backbone.decoder(features)
        head = self.backbone.segmentation_head
        raw_logit = head[1](head[0](decoded))
        center = head[2](raw_logit)
        aux = {'center': center}
        if self.slab_fusion is None:
            pred = center
        else:
            delta_nb = self.slab_fusion(decoded.detach(), features[1].detach())
            neighbors = torch.tanh(raw_logit.detach().float() + delta_nb)
            aux['neighbors'] = neighbors
            pred = torch.cat([neighbors[:, :1], center.float(), neighbors[:, 1:]], dim=1)
        return (pred, aux) if return_aux else pred
