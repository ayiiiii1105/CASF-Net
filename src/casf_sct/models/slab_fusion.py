import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.building_blocks.helper import convert_dim_to_conv_op

Convolution = convert_dim_to_conv_op(2)


class DecoupledSlabFusionHead(nn.Module):
    """Independent residual logits for adjacent physical slices."""

    def __init__(self, dec_ch: int = 16, f1_ch: int = 64, mid_ch: int = 32):
        super().__init__()
        self.stem_proj = nn.Sequential(
            Convolution(f1_ch, 16, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.residual_net = nn.Sequential(
            Convolution(dec_ch + 16, mid_ch, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, mid_ch, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            Convolution(mid_ch, 2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.residual_net[-1].weight)
        nn.init.zeros_(self.residual_net[-1].bias)

    def forward(self, decoder_out_det: torch.Tensor, f1_det: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=decoder_out_det.device.type, enabled=False):
            d_f = decoder_out_det.float()
            f1_p = self.stem_proj(f1_det.float())
            if f1_p.shape[-2:] != d_f.shape[-2:]:
                f1_p = F.interpolate(f1_p, size=d_f.shape[-2:], mode="bilinear", align_corners=False)
            return self.residual_net(torch.cat([d_f, f1_p], dim=1))
