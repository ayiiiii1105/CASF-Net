import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.building_blocks.helper import convert_dim_to_conv_op

Convolution = convert_dim_to_conv_op(2)


class RelativeContrastAdapter(nn.Module):
    """Multi-scale, noise-calibrated relative contrast descriptors."""

    OFFSETS_R2 = ((2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2))
    OFFSETS_R8 = ((8, 0), (-8, 0), (0, 8), (0, -8), (6, 6), (-6, -6), (6, -6), (-6, 6))

    def __init__(self, c1: int = 64, c2: int = 64, tau: float = 0.0813, mid_ch: int = 32):
        super().__init__()
        self.register_buffer("scale_sq", torch.tensor(float(tau) ** 2, dtype=torch.float32))
        self.stage1_proj = nn.Sequential(
            Convolution(14, mid_ch, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, c1, kernel_size=1, bias=True),
        )
        self.stage2_proj = nn.Sequential(
            Convolution(9, mid_ch, kernel_size=3, stride=2, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, c2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.stage1_proj[-1].weight)
        nn.init.zeros_(self.stage1_proj[-1].bias)
        nn.init.zeros_(self.stage2_proj[-1].weight)
        nn.init.zeros_(self.stage2_proj[-1].bias)

    def _valid_pool(self, feat: torch.Tensor, valid: torch.Tensor, pool_k: int) -> torch.Tensor:
        if pool_k <= 1:
            return feat * valid
        pad = pool_k // 2
        num = F.avg_pool2d(feat * valid, kernel_size=pool_k, stride=1, padding=pad)
        den = F.avg_pool2d(valid, kernel_size=pool_k, stride=1, padding=pad).clamp_min(1e-6)
        return (num / den) * valid

    def _inplane_ordinal(
        self,
        m0: torch.Tensor,
        valid: torch.Tensor,
        offsets: tuple[tuple[int, int], ...],
        pool_k: int,
    ) -> torch.Tensor:
        H, W = m0.shape[-2:]
        max_r = max(max(abs(dy), abs(dx)) for dy, dx in offsets)
        pm = F.pad(m0, (max_r, max_r, max_r, max_r), mode="constant", value=0.0)
        pv = F.pad(valid, (max_r, max_r, max_r, max_r), mode="constant", value=0.0)
        scale_sq = self.scale_sq.to(device=m0.device, dtype=torch.float32)

        psis = []
        u_sum = torch.zeros_like(m0)
        v_sum = torch.zeros_like(m0)
        for dy, dx in offsets:
            nb = pm[:, :, max_r + dy : max_r + dy + H, max_r + dx : max_r + dx + W]
            v_nb = pv[:, :, max_r + dy : max_r + dy + H, max_r + dx : max_r + dx + W]
            pair_v = valid * v_nb
            d = m0 - nb
            d2 = d * d
            denom = torch.sqrt(d2 + scale_sq)
            psis.append((d / denom) * pair_v)
            u_sum = u_sum + (d2 / (d2 + scale_sq)) * pair_v
            v_sum = v_sum + pair_v

        sym = [0.5 * (psis[2 * i] + psis[2 * i + 1]) for i in range(4)]
        anti = [0.5 * (psis[2 * i] - psis[2 * i + 1]) for i in range(4)]
        u_mean = (u_sum / v_sum.clamp_min(1.0)) * valid
        desc = torch.cat(sym + anti + [u_mean], dim=1)  # (B, 9, H, W)
        return self._valid_pool(desc, valid, pool_k)

    def _throughplane_ordinal(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # x: (B, 5, H, W) ordered [m_{-2}, m_{-1}, m_0, m_{+1}, m_{+2}]
        scale_sq = self.scale_sq.to(device=x.device, dtype=torch.float32)
        m0 = x[:, 2:3]
        comps = []
        u_acc = torch.zeros_like(m0)
        for neg_idx, pos_idx in ((1, 3), (0, 4)):
            dn = m0 - x[:, neg_idx : neg_idx + 1]
            dp = m0 - x[:, pos_idx : pos_idx + 1]
            dn2, dp2 = dn * dn, dp * dp
            pn = (dn / torch.sqrt(dn2 + scale_sq)) * valid
            pp = (dp / torch.sqrt(dp2 + scale_sq)) * valid
            comps.append(0.5 * (pn + pp))
            comps.append(0.5 * (pn - pp))
            u_acc = u_acc + (dn2 / (dn2 + scale_sq)) * valid + (dp2 / (dp2 + scale_sq)) * valid
        comps.append(0.25 * u_acc)
        desc = torch.cat(comps, dim=1)  # (B, 5, H, W)
        return self._valid_pool(desc, valid, pool_k=3)

    def forward(
        self,
        x: torch.Tensor,
        in_grid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            m0 = xf[:, 2:3]
            if in_grid is None:
                valid = torch.ones_like(m0)
            else:
                valid = in_grid.float()
                if valid.ndim == 3:
                    valid = valid.unsqueeze(1)
            desc_r2 = self._inplane_ordinal(m0, valid, self.OFFSETS_R2, pool_k=3)
            desc_z = self._throughplane_ordinal(xf, valid)
            desc_r8 = self._inplane_ordinal(m0, valid, self.OFFSETS_R8, pool_k=5)
            d_f1 = self.stage1_proj(torch.cat([desc_r2, desc_z], dim=1))
            d_f2 = self.stage2_proj(F.avg_pool2d(desc_r8, kernel_size=2, stride=2))
            return d_f1, d_f2
