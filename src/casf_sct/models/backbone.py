import hashlib
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.nn import functional as F


class NativeBatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        if not x.is_cuda or not hasattr(torch.ops.aten, '_native_batch_norm_legit'):
            return super().forward(x)
        self._check_input_dim(x)
        factor = 0.0 if self.momentum is None else self.momentum
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            factor = 1.0 / float(self.num_batches_tracked) if self.momentum is None else self.momentum
        train = self.training or (self.running_mean is None and self.running_var is None)
        mean = self.running_mean if not self.training or self.track_running_stats else None
        var = self.running_var if not self.training or self.track_running_stats else None
        if train:
            F._verify_batch_size(x.size())
        if self.eps <= 0:
            raise ValueError('positive BatchNorm epsilon required')
        if mean is None and var is None:
            return torch.ops.aten._native_batch_norm_legit.no_stats(
                x, self.weight, self.bias, train, factor, self.eps)[0]
        return torch.ops.aten._native_batch_norm_legit.default(
            x, self.weight, self.bias, mean, var, train, factor, self.eps)[0]


def use_native_batchnorm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d) and not isinstance(child, NativeBatchNorm2d):
            tensor = next(child.parameters(), next(child.buffers(), None))
            kwargs = {} if tensor is None else {'device': tensor.device, 'dtype': tensor.dtype}
            replacement = NativeBatchNorm2d(child.num_features, eps=child.eps,
                momentum=child.momentum, affine=child.affine,
                track_running_stats=child.track_running_stats,
                bias=child.bias is not None, **kwargs)
            replacement.load_state_dict(child.state_dict())
            replacement.train(child.training)
            setattr(module, name, replacement)
        else:
            use_native_batchnorm(child)
    return module


IMAGENET_R34_5CH_SHA256 = "da36cac813e07e3d061c3504afd8fa1fb0b1c03561f7f31ab5d409bf1db4d43a"


def encoder_state_sha256(model):
    sd = model.encoder.state_dict()
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_backbone(encoder_weights: str | None = None):
    if encoder_weights not in (None, "imagenet"):
        raise ValueError(f"Unsupported encoder_weights for build_backbone: {encoder_weights!r}")
    model = use_native_batchnorm(smp.UnetPlusPlus(
        encoder_name='resnet34', encoder_weights=encoder_weights,
        in_channels=5, classes=1, activation='tanh'))
    if encoder_weights == "imagenet":
        got = encoder_state_sha256(model)
        if got != IMAGENET_R34_5CH_SHA256:
            raise RuntimeError(
                f"ImageNet ResNet34 5ch encoder SHA-256 mismatch: got {got}, expected {IMAGENET_R34_5CH_SHA256}"
            )
    return model
