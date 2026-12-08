import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.building_blocks.helper import convert_dim_to_conv_op

Convolution = convert_dim_to_conv_op(2)


def _best_gn_groups(channels: int, max_groups: int = 32) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if g <= max_groups and channels % g == 0:
            return g
    return 1


class LongRangeAxialContextEncoder(nn.Module):
    """Shared slice encoding with symmetric axial differences."""

    def __init__(self, c2: int = 64, stem_ch: int = 32, n_radii: int = 2, use_gn: bool = False):
        super().__init__()
        self.n_radii = int(n_radii)

        def _norm(ch: int) -> nn.Module:
            if use_gn:
                return nn.GroupNorm(_best_gn_groups(ch, 8), ch)
            return nn.BatchNorm2d(ch)

        self.slice_encoder = nn.Sequential(
            Convolution(1, 24, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(24),
            nn.SiLU(inplace=True),
            Convolution(24, stem_ch, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(stem_ch),
            nn.SiLU(inplace=True),
            Convolution(stem_ch, stem_ch, kernel_size=3, stride=1, padding=1, bias=False),
            _norm(stem_ch),
            nn.SiLU(inplace=True),
        )
        self.residual_proj = Convolution(stem_ch * 2 * self.n_radii, c2, kernel_size=1, bias=True)
        nn.init.zeros_(self.residual_proj.weight)
        nn.init.zeros_(self.residual_proj.bias)

    def forward(self, m0: torch.Tensor, z_extra: torch.Tensor, f2: torch.Tensor,
                in_grid: torch.Tensor | None = None) -> torch.Tensor:
        # m0: (B, 1, H, W), z_extra: (B, 2*R, H, W) ordered [-r_R, ..., -r_1, +r_1, ..., +r_R]
        B, _, H, W = m0.shape
        R = self.n_radii
        if z_extra.shape[1] != 2 * R:
            raise ValueError(f"Expected {2*R} axial persist slices, got {z_extra.shape[1]}")
        stack = torch.cat([z_extra[:, :R], m0, z_extra[:, R:]], dim=1)  # (B, 2*R+1, H, W)
        S = 2 * R + 1
        feats = self.slice_encoder(stack.reshape(B * S, 1, H, W))
        _, C, Hs, Ws = feats.shape
        feats = feats.reshape(B, S, C, Hs, Ws)
        f0 = feats[:, R]
        diffs = []
        # Pair innermost to outermost: (R-1, R+1), (R-2, R+2), ..., (0, 2*R)
        for k in range(1, R + 1):
            fm = feats[:, R - k]
            fp = feats[:, R + k]
            diffs.append(0.5 * (fp + fm) - f0)
            diffs.append((fp - fm).abs())
        delta = self.residual_proj(torch.cat(diffs, dim=1))
        if delta.shape[-2:] != f2.shape[-2:]:
            delta = F.interpolate(delta, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return f2 + delta
