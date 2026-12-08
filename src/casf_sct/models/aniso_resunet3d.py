import torch
from torch import nn
from torch.nn import functional as F
from dynamic_network_architectures.building_blocks.helper import convert_dim_to_conv_op

Convolution = convert_dim_to_conv_op(3)


def _best_gn_groups(channels: int, max_groups: int = 32) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if g <= max_groups and channels % g == 0:
            return g
    return 1


class AnisotropicResBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int, k1=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        p1 = tuple(k // 2 for k in k1)
        self.first_conv = Convolution(c_in, c_out, kernel_size=k1, stride=stride, padding=p1, bias=False)
        self.gn1 = nn.GroupNorm(_best_gn_groups(c_out, 16), c_out)
        self.second_conv = Convolution(c_out, c_out, kernel_size=(3, 3, 3), stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_best_gn_groups(c_out, 16), c_out)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if (c_in == c_out and stride == (1, 1, 1))
            else Convolution(c_in, c_out, kernel_size=1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.first_conv(x)))
        h = self.gn2(self.second_conv(h))
        return self.act(h + self.skip(x))


class AnisotropicResUNet3D(nn.Module):
    """Anisotropic 3D Residual U-Net tuned to 1x1x3 mm spacing (stride (1,2,2) at stage 0).

    Input: (B, 1, 24, 192, 192) -> Output: (B, 1, 24, 192, 192) in [-1, 1].
    Group normalization at each residual stage.
    """

    def __init__(self, channels=(32, 64, 128, 256, 320)):
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.enc0 = AnisotropicResBlock3D(1, c0, k1=(1, 3, 3), stride=(1, 1, 1))
        self.enc1 = AnisotropicResBlock3D(c0, c1, k1=(1, 3, 3), stride=(1, 2, 2))  # 24x96x96
        self.enc2 = AnisotropicResBlock3D(c1, c2, k1=(3, 3, 3), stride=(2, 2, 2))  # 12x48x48
        self.enc3 = AnisotropicResBlock3D(c2, c3, k1=(3, 3, 3), stride=(2, 2, 2))  # 6x24x24
        self.bottleneck = AnisotropicResBlock3D(c3, c4, k1=(3, 3, 3), stride=(2, 2, 2)) # 3x12x12

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.dec3 = AnisotropicResBlock3D(c3 * 2, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.dec2 = AnisotropicResBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.dec1 = AnisotropicResBlock3D(c1 * 2, c1)
        self.up0 = nn.ConvTranspose3d(c1, c0, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec0 = AnisotropicResBlock3D(c0 * 2, c0, k1=(1, 3, 3))
        self.out_conv = Convolution(c0, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        f0 = self.enc0(x)
        f1 = self.enc1(f0)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        fb = self.bottleneck(f3)

        h3 = self.dec3(torch.cat([self.up3(fb), f3], dim=1))
        h2 = self.dec2(torch.cat([self.up2(h3), f2], dim=1))
        h1 = self.dec1(torch.cat([self.up1(h2), f1], dim=1))
        h0 = self.dec0(torch.cat([self.up0(h1), f0], dim=1))
        pred = torch.tanh(self.out_conv(h0))
        if return_aux:
            return pred, {}
        return pred
