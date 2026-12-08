from itertools import product
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from ..data.cohort import _cut_plane, tile_context
from ..metrics.image_metrics import evaluate, structural_scores


def positions(n, patch, stride):
    if stride <= 0 or stride > patch:
        raise ValueError('stride must be in (0, patch]')
    last = max(0, n-patch)
    result = list(range(0, last+1, stride))
    if result[-1] != last:
        result.append(last)
    return result


def _device_input(array, device, channels_last=False):
    x = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


@torch.inference_mode()
def predict_tiled_25d(model, mri, batch_size=8, channels=5, patch=256, stride=128,
                     device='cuda', channels_last=False, tile_kwargs_builder=None):
    """Full MRI coverage and Gaussian-weighted fusion before any scoring."""
    model.eval()
    nx, ny, nz = mri.shape
    height, width = max(ny, patch), max(nx, patch)
    grid = list(product(range(nz), positions(height, patch, stride), positions(width, patch, stride)))
    output = torch.zeros((nz, height, width), device=device, dtype=torch.float32)
    denominator = torch.zeros_like(output)
    coord = torch.arange(patch, device=device, dtype=torch.float32) - (patch-1)/2
    gaussian = torch.exp(-.5*(coord/(patch/8))**2)
    weight = (gaussian[:, None]*gaussian[None]).clamp_min(1e-3)
    for start in range(0, len(grid), batch_size):
        tasks = grid[start:start+batch_size]
        tiles = []
        for z, y0, x0 in tasks:
            indices = np.clip(np.arange(z-channels//2, z-channels//2+channels), 0, nz-1)
            tiles.append(np.stack([_cut_plane(mri, int(k), x0, y0, patch, 0) for k in indices]))
        x = _device_input(np.stack(tiles), device, channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(device).startswith('cuda')):
            if tile_kwargs_builder is None:
                predictions = model(x).float()[:, 0]
            else:
                keywords = tile_kwargs_builder(tuple(tasks), device=device)
                predictions = model(x, **keywords).float()[:, 0]
        for i, (z, y0, x0) in enumerate(tasks):
            output[z, y0:y0+patch, x0:x0+patch].add_(predictions[i]*weight)
            denominator[z, y0:y0+patch, x0:x0+patch].add_(weight)
    if not bool((denominator > 0).all()):
        raise RuntimeError('incomplete MRI-grid prediction coverage')
    output.div_(denominator)
    output = (output[:, :ny, :nx] + 1) * (4095/2) - 1024
    return output.permute(2, 1, 0).cpu().numpy()


@torch.inference_mode()
def predict_tiled_3d(model, mri, batch_size=2, depth=24, patch=192, stride_depth=12,
                     stride=96, device='cuda'):
    """Native thin-volume blocks cover the whole MRI, without CT-guided centers."""
    model.eval()
    nx, ny, nz = mri.shape
    padded_d, height, width = max(nz, depth), max(ny, patch), max(nx, patch)
    grid = list(product(positions(padded_d, depth, stride_depth),
                        positions(height, patch, stride), positions(width, patch, stride)))
    output = torch.zeros((padded_d, height, width), device=device, dtype=torch.float32)
    denominator = torch.zeros_like(output)
    axes = []
    for length in (depth, patch, patch):
        coordinate = torch.arange(length, device=device, dtype=torch.float32)-(length-1)/2
        axes.append(torch.exp(-.5*(coordinate/(length/8))**2))
    weight = (axes[0][:, None, None]*axes[1][None, :, None]*axes[2][None, None, :]).clamp_min(1e-3)
    for start in range(0, len(grid), batch_size):
        tasks = grid[start:start+batch_size]
        tiles = []
        for z0, y0, x0 in tasks:
            indices = np.clip(np.arange(z0, z0+depth), 0, nz-1)
            tiles.append(np.stack([_cut_plane(mri, int(k), x0, y0, patch, 0) for k in indices])[None])
        x = _device_input(np.stack(tiles), device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(device).startswith('cuda')):
            predictions = model(x).float()[:, 0]
        for index, (z0, y0, x0) in enumerate(tasks):
            output[z0:z0+depth, y0:y0+patch, x0:x0+patch].add_(predictions[index]*weight)
            denominator[z0:z0+depth, y0:y0+patch, x0:x0+patch].add_(weight)
    if not bool((denominator > 0).all()):
        raise RuntimeError('incomplete native 3D MRI-grid coverage')
    output.div_(denominator)
    output = (output[:nz, :ny, :nx]+1)*(4095/2)-1024
    return output.permute(2, 1, 0).cpu().numpy()


@torch.inference_mode()
def predict_tiled_slab_fusion(
    model: nn.Module,
    mri: np.ndarray,
    batch_size: int = 12,
    channels: int = 5,
    patch: int = 256,
    stride: int = 128,
    device: str = "cuda",
    tile_kwargs_builder=None,
    slab_weights: tuple[float, float, float] = (0.20, 0.60, 0.20),
    return_center: bool = False,
):
    """MRI-only overlapping-slab volumetric fusion for 3-slice adjacent-slab models."""
    model.eval()
    nx, ny, nz = mri.shape
    height, width = max(ny, patch), max(nx, patch)
    grid = list(product(range(nz), positions(height, patch, stride), positions(width, patch, stride)))
    out_fused = torch.zeros((nz, height, width), device=device, dtype=torch.float32)
    den_fused = torch.zeros_like(out_fused)
    out_center = torch.zeros_like(out_fused) if return_center else None
    den_center = torch.zeros_like(out_fused) if return_center else None

    coord = torch.arange(patch, device=device, dtype=torch.float32) - (patch - 1) / 2
    gaussian = torch.exp(-0.5 * (coord / (patch / 8)) ** 2)
    weight = (gaussian[:, None] * gaussian[None]).clamp_min(1e-3)
    w_slab = tuple(float(w) for w in slab_weights)

    for start in range(0, len(grid), batch_size):
        tasks = grid[start : start + batch_size]
        tiles = []
        for z, y0, x0 in tasks:
            indices = np.clip(np.arange(z - channels // 2, z - channels // 2 + channels), 0, nz - 1)
            tiles.append(np.stack([_cut_plane(mri, int(k), x0, y0, patch, 0) for k in indices]))
        x = torch.from_numpy(np.ascontiguousarray(np.stack(tiles), dtype=np.float32)).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            if tile_kwargs_builder is None:
                preds = model(x).float()
            else:
                keywords = tile_kwargs_builder(tuple(tasks), device=device)
                preds = model(x, **keywords).float()
        if preds.ndim != 4 or preds.shape[1] != 3:
            raise ValueError(f"predict_tiled_slab_fusion expected (B, 3, H, W), got {tuple(preds.shape)}")
        for i, (z, y0, x0) in enumerate(tasks):
            if return_center:
                out_center[z, y0 : y0 + patch, x0 : x0 + patch].add_(preds[i, 1] * weight)
                den_center[z, y0 : y0 + patch, x0 : x0 + patch].add_(weight)
            for ch_idx, (dz, sw) in enumerate(((-1, w_slab[0]), (0, w_slab[1]), (1, w_slab[2]))):
                zk = z + dz
                if 0 <= zk < nz and sw > 0.0:
                    w_eff = weight * sw
                    out_fused[zk, y0 : y0 + patch, x0 : x0 + patch].add_(preds[i, ch_idx] * w_eff)
                    den_fused[zk, y0 : y0 + patch, x0 : x0 + patch].add_(w_eff)

    if not bool((den_fused > 0).all()):
        raise RuntimeError("incomplete MRI-grid adjacent-slab fused prediction coverage")
    out_fused.div_(den_fused)
    hu_fused = ((out_fused[:, :ny, :nx] + 1.0) * (4095.0 / 2.0) - 1024.0).permute(2, 1, 0).cpu().numpy()
    if not return_center:
        return hu_fused
    if not bool((den_center > 0).all()):
        raise RuntimeError("incomplete MRI-grid adjacent-slab center prediction coverage")
    out_center.div_(den_center)
    hu_center = ((out_center[:, :ny, :nx] + 1.0) * (4095.0 / 2.0) - 1024.0).permute(2, 1, 0).cpu().numpy()
    return hu_fused, hu_center


def summarize_records(records):
    """Aggregate patient-equal mean and population SD across overall and per-center subsets."""
    def extract(row):
        return {
            'MAE_HU': row['windowed']['MAE_HU'],
            'RMSE_HU': row['windowed']['RMSE_HU'],
            'PSNR_dB': row['PSNR_dB'],
            'nRMSE': row['nRMSE'],
            'SSIM': row['SSIM'],
            'bone_MAE_HU': row['unclipped_tissue_errors']['bone']['MAE_HU'],
            'air_MAE_HU': row['unclipped_tissue_errors']['air']['MAE_HU'],
            'other_tissue_MAE_HU': row['unclipped_tissue_errors']['other_tissue']['MAE_HU'],
            'bone_Dice': row['structural']['bone_Dice'],
            'air_Dice': row['structural']['air_Dice'],
            'Gz_MAE_HU_per_mm': row['structural']['Gz_MAE_HU_per_mm'],
        }

    def agg(rows):
        flat = [extract(r) for r in rows]
        out = {'patients': len(rows), 'metrics': {}}
        if not flat:
            return out
        for k in flat[0]:
            vals = [x[k] for x in flat if x[k] is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                out['metrics'][k] = {
                    'mean': float(arr.mean()),
                    'sd': float(arr.std(ddof=0)),
                    'n': int(len(vals)),
                }
            else:
                out['metrics'][k] = {'mean': None, 'sd': None, 'n': 0}
        return out

    centers = sorted({r['center'] for r in records})
    return {
        'overall': agg(records),
        'centers': {c: agg([r for r in records if r['center'] == c]) for c in centers},
    }


def evaluate_cohort(
    model,
    cohort,
    role,
    device='cpu',
    output=None,
    batch_size=None,
    max_cases=None,
    save_predictions=True,
    verbose=False,
):
    """Predict entire volumes before consulting any voxel of the reference CT."""
    model.to(device).eval()
    uids = cohort.uids(role)
    if max_cases is not None:
        uids = uids[: int(max_cases)]
    results = []
    total = len(uids)
    for idx, uid in enumerate(uids, start=1):
        t0 = time.perf_counter()
        sample = cohort.load(uid)
        mri = sample['mri']
        if hasattr(model, 'config'):
            predict = predict_tiled_slab_fusion if model.config.use_dsrf else predict_tiled_25d
            pred = predict(model, mri, batch_size=batch_size or 8, device=device,
                           tile_kwargs_builder=tile_context(mri, model.config))
        else:
            pred = predict_tiled_3d(model, mri, device=device, batch_size=batch_size or 2)
        if output is not None and save_predictions:
            path = Path(output) / role / (uid + '.npy')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, pred, allow_pickle=False)
        scores = evaluate(sample['reference'], pred, sample['roi'], sample['reference_support'])
        scores.update(case_uid=uid, center=sample['center'], structural=structural_scores(sample, pred))
        results.append(scores)
        if verbose:
            dt = time.perf_counter() - t0
            print(
                f"[{idx}/{total}] {uid} ({sample['center']}) | "
                f"MAE={scores['windowed']['MAE_HU']:.2f} HU | "
                f"RMSE={scores['windowed']['RMSE_HU']:.2f} HU | "
                f"PSNR={scores['PSNR_dB']:.2f} dB | "
                f"SSIM={scores['SSIM']:.4f} | "
                f"Gz={scores['structural']['Gz_MAE_HU_per_mm']:.2f} ({dt:.2f}s)",
                flush=True,
            )
    return results
