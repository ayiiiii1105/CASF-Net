from .casf_net import CASFConfig, CASFNet
from .aniso_resunet3d import AnisotropicResUNet3D


def build_model(config, initialize_encoder=False):
    if config['model'] == '3D ResUNet':
        return AnisotropicResUNet3D()
    return CASFNet(CASFConfig(**config['modules']), config['encoder_weights'] if initialize_encoder else None)

from .contrast_adapter import RelativeContrastAdapter
from .axial_context import LongRangeAxialContextEncoder
from .slab_fusion import DecoupledSlabFusionHead
from .aniso_resunet3d import AnisotropicResBlock3D
