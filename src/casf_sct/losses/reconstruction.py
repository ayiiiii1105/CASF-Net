import torch
from .counterfactual import preserve_batchnorm_stats, synthesize_counterfactual_mri

def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """View-equal masked L1."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        y = target.float()
        err = torch.where(mask, (p - y).abs(), 0.0)
        dims = tuple(range(1, pred.ndim))
        denom = mask.sum(dim=dims).clamp_min(1).float()
        return (err.sum(dim=dims) / denom).mean()


def adjacent_slab_l1_loss(
    pred_nb: torch.Tensor,
    y_nb: torch.Tensor,
    mask_nb: torch.Tensor,
) -> torch.Tensor:
    """Boundary-safe per-view masked L1 strictly on adjacent slices [z-1, z+1] (no dZ blur)."""
    with torch.autocast(device_type=pred_nb.device.type, enabled=False):
        p = pred_nb.float()
        y = y_nb.float()
        m = mask_nb.bool()
        err = torch.where(m, (p - y).abs(), 0.0)
        cnt = m.sum(dim=(2, 3))  # (B, 2)
        has_s = (cnt > 0).float()
        sl_l1 = (err.sum(dim=(2, 3)) / cnt.clamp_min(1).float()) * has_s
        n_active = has_s.sum(dim=1)  # (B,)
        has_any = (n_active > 0).float()
        view_l1 = (sl_l1.sum(dim=1) / n_active.clamp_min(1.0)) * has_any
        return view_l1.sum() / has_any.sum().clamp_min(1.0)


def casf_training_step(model, batch, epoch, sampler=None):
    """Return the trunk loss and independent adjacent-slab loss (if present)."""
    def terms(x, z, grid, selection):
        with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            _, aux = model(x, z_extra=z, in_grid=grid, return_aux=True)
        center = masked_l1_loss(aux['center'], batch['y'][selection], batch['mask'][selection])
        slab = None
        if 'neighbors' in aux:
            slab = adjacent_slab_l1_loss(aux['neighbors'], batch['y_slab'][selection][:, (0,2)],
                                         batch['mask_slab'][selection][:, (0,2)])
        return center, slab

    x, z, grid = batch['x'], batch.get('z_extra'), batch.get('in_grid')
    center, slab = terms(x, z, grid, slice(None))
    if model.config.use_crca and epoch >= 3:
        idx = sampler.select(x)
        perturbed, axial = synthesize_counterfactual_mri(x[idx], grid[idx], z_extra=z[idx] if z is not None else None,
                                                         generator=sampler.generator)
        with preserve_batchnorm_stats(model):
            c, s = terms(perturbed, axial, grid[idx], idx)
        center = center + .15 * c
        if slab is not None:
            slab = slab + .15 * s
    return center, slab
