"""Self-contained cohort access and patient-balanced MRI-grid sampling."""
import json
import os
from pathlib import Path
import nibabel as nib
import numpy as np
import torch


def default_data_dir() -> Path:
    env = os.environ.get('CASF_DATA_DIR')
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / 'data'


class Cohort:
    """Read-only access to the standardized local NIfTI cohort in data/."""

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir is not None else default_data_dir()
        manifest_path = self.data_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'Dataset manifest not found: {manifest_path}')
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.index = {row['case_uid']: row for row in self.manifest['cases']}

    def uids(self, role=None):
        if role is None:
            return sorted(self.index.keys())
        return sorted(uid for uid, row in self.index.items() if row['role'] == role)

    def load(self, uid):
        if uid not in self.index:
            raise KeyError(f'Unknown case_uid: {uid}')
        row = self.index[uid]
        files = row['files']
        mri_img = nib.load(self.data_dir / files['mri'])
        ct_img = nib.load(self.data_dir / files['ct'])
        roi_img = nib.load(self.data_dir / files['roi'])
        sup_img = nib.load(self.data_dir / files['ct_support'])
        affine = (
            np.asarray(row['affine_RAS_mm'], dtype=np.float64)
            if 'affine_RAS_mm' in row
            else np.asarray(mri_img.affine, dtype=np.float64)
        )
        return {
            'case_uid': row['case_uid'],
            'role': row['role'],
            'center': row['center'],
            'axes': 'XYZ',
            'affine_RAS_mm': affine,
            'work_spacing_mm': list(row.get('work_spacing_mm', [1.0, 1.0, 3.0])),
            'mri': np.asanyarray(mri_img.dataobj).astype(np.float32, copy=False),
            'reference': np.asanyarray(ct_img.dataobj).astype(np.float32, copy=False),
            'roi': np.asanyarray(roi_img.dataobj).astype(bool, copy=False),
            'reference_support': np.asanyarray(sup_img.dataobj).astype(bool, copy=False),
        }


def _cut_plane(array, z, x0, y0, size, fill):
    """XYZ slice -> HW crop with input-grid-only zero/constant padding."""
    nx, ny, _ = array.shape
    ax, ay = max(x0, 0), max(y0, 0)
    bx, by = min(x0 + size, nx), min(y0 + size, ny)
    out = np.full((size, size), fill, dtype=array.dtype)
    if bx > ax and by > ay:
        out[ay-y0:by-y0, ax-x0:bx-x0] = array[ax:bx, ay:by, z].T
    return out


def sample_view(sample, rng, channels=5, size=256, depth=1, augment=True, config=None):
    """Sample MRI-grid crops, rejecting only absent supervision.

    Target never defines an input crop bounding box. All MRI channels retain their
    complete local field. Inference never calls this training-only sampler.
    """
    mri = sample['mri']
    nx, ny, nz = mri.shape
    roi = sample['roi']
    z_eligible = np.asarray(sample['_sampling_z']) if '_sampling_z' in sample else np.flatnonzero(np.any(roi, axis=(0, 1)))
    if not len(z_eligible):
        raise ValueError('no supervised slice: ' + sample['case_uid'])
    for _ in range(64):
        z = int(rng.choice(z_eligible))
        # Random crops only use MRI extents, including padding for small planes.
        x0 = int(rng.integers(0, nx-size+1)) if nx >= size else (nx-size)//2
        y0 = int(rng.integers(0, ny-size+1)) if ny >= size else (ny-size)//2
        z0 = int(np.clip(z-depth//2, 0, nz-depth)) if nz >= depth else (nz-depth)//2
        zs = np.arange(z0, z0+depth) if depth > 1 else np.array([z])
        masks = [_cut_plane(roi, int(k), x0, y0, size, False) if 0 <= k < nz
                 else np.zeros((size, size), bool) for k in zs]
        mask = np.stack(masks)
        if mask.any():
            break
    else:
        raise ValueError('no legal random crop after 64 attempts: ' + sample['case_uid'])
    if depth > 1:
        x = np.stack([_cut_plane(mri, int(np.clip(k, 0, nz-1)), x0, y0, size, 0) for k in zs])[None]
    else:
        inputs = np.clip(np.arange(z-channels//2, z-channels//2+channels), 0, nz-1)
        x = np.stack([_cut_plane(mri, int(k), x0, y0, size, 0) for k in inputs])
    y = np.stack([_cut_plane(sample['reference'], int(k), x0, y0, size, -1024) if 0 <= k < nz
                  else np.full((size, size), -1024, np.float32) for k in zs])
    y = (np.clip(y, -1024, 3071) + 1024) * np.float32(2/4095) - 1
    if depth > 1:
        y, mask = y[None], mask[None]
    context = {}
    if config is not None:
        context = _context(mri, z, y0, x0, size, config)
        if config.use_dsrf:
            ys, masks = [], []
            for k in (z-1, z, z+1):
                if 0 <= k < nz:
                    ref = _cut_plane(sample['reference'], k, x0, y0, size, -1024.)
                    ys.append((np.clip(ref, -1024., 3071.) + 1024.) * np.float32(2/4095) - 1.)
                    masks.append(_cut_plane(roi, k, x0, y0, size, False))
                else:
                    ys.append(np.zeros((size, size), np.float32))
                    masks.append(np.zeros((size, size), bool))
            context.update(y_slab=np.stack(ys), mask_slab=np.stack(masks))
    if augment:
        if rng.random() < .5:
            x, y, mask = x[..., ::-1], y[..., ::-1], mask[..., ::-1]
            context = {k: np.ascontiguousarray(v[..., ::-1]) for k, v in context.items()}
        if rng.random() < .5:
            gain = np.float32(rng.uniform(.9, 1.1))
            x = x * gain
            if 'z_extra' in context:
                context['z_extra'] *= gain
    return {**context, 'x': np.ascontiguousarray(x, dtype=np.float32),
            'y': np.ascontiguousarray(y, dtype=np.float32),
            'mask': np.ascontiguousarray(mask, dtype=bool),
            'uid': sample['case_uid'], 'location_xyz': [x0, y0, z]}


class PatientBatches:
    """Eight views/patient, shuffled case blocks; every default batch is distinct.

    Geometry RNG is per (seed, epoch, sorted patient index, view), independent of
    model construction, augmentation workers and different batch packing.
    """
    def __init__(self, store, uids, batch_size=8, views=8, channels=5, size=256,
                 depth=1, seed=42, block_patients=8, augment=True, *,
                 view_builder=None, extra_tensor_keys=()):
        self.store, self.uids = store, sorted(uids)
        self.batch_size, self.views = batch_size, views
        self.channels, self.size, self.depth = channels, size, depth
        self.seed, self.augment = seed, augment
        self.view_builder = view_builder
        self.extra_tensor_keys = tuple(extra_tensor_keys)
        if (len(set(self.extra_tensor_keys)) != len(self.extra_tensor_keys)
                or set(self.extra_tensor_keys)&{'x', 'y', 'mask', 'uids', 'views', 'locations_xyz'}
                or (self.extra_tensor_keys and view_builder is None)):
            raise ValueError('extra tensor keys require an explicit view builder and unique new names')
        self.block_patients = max(block_patients, batch_size)
        if len(self.uids) % self.batch_size or self.block_patients % self.batch_size:
            raise ValueError('patient count and block size must be divisible by physical batch')
        self.patient_index = {u: i for i, u in enumerate(self.uids)}

    def epoch(self, epoch, start_batch=0):
        order_rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 917]))
        order = order_rng.permutation(self.uids)
        batch_index = 0
        for begin in range(0, len(order), self.block_patients):
            group = list(order[begin:begin+self.block_patients])
            cases = {}
            for view in range(self.views):
                view_group = order_rng.permutation(group).tolist()
                for offset in range(0, len(view_group), self.batch_size):
                    selected = view_group[offset:offset+self.batch_size]
                    if len(selected) != self.batch_size:
                        raise ValueError('partial patient batch')
                    if batch_index < start_batch:
                        batch_index += 1
                        continue
                    for uid in selected:
                        if uid not in cases:
                            cases[uid] = self.store.load(uid)
                    batch_index += 1
                    builder = sample_view if self.view_builder is None else self.view_builder
                    samples = [builder(cases[uid], np.random.default_rng(
                        np.random.SeedSequence([self.seed, epoch, self.patient_index[uid], view])),
                        channels=self.channels, size=self.size, depth=self.depth,
                        augment=self.augment) for uid in selected]
                    batch = {key: torch.from_numpy(np.stack([s[key] for s in samples]))
                             for key in ('x', 'y', 'mask')+self.extra_tensor_keys}
                    batch['uids'] = selected
                    batch['locations_xyz'] = [s['location_xyz'] for s in samples]
                    batch['views'] = [view] * len(selected)
                    yield batch


def _context(mri, z, y, x, patch, config):
    result = {}
    nx, ny, nz = mri.shape
    if config.use_crca:
        grid = np.zeros((1, patch, patch), bool)
        grid[:, max(0,-y):min(patch,ny-y), max(0,-x):min(patch,nx-x)] = True
        result['in_grid'] = grid
    if config.use_lrac:
        result['z_extra'] = np.stack([_cut_plane(mri, int(np.clip(z+d, 0, nz-1)), x, y, patch, 0.) for d in (-6,-4,4,6)])
    return result


def tile_context(mri, config, patch=256):
    def build(tasks, device='cpu'):
        rows = [_context(mri, *task, patch, config) for task in tasks]
        return {key: torch.from_numpy(np.stack([r[key] for r in rows])).to(device) for key in rows[0]}
    return build
