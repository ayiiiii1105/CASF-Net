"""Standalone offline verification suite for the self-contained CASF-Net release."""
import json
from pathlib import Path
import re
import sys
import unittest

sys.dont_write_bytecode = True
RELEASE = Path(__file__).resolve().parents[1]
if str(RELEASE / 'src') not in sys.path:
    sys.path.insert(0, str(RELEASE / 'src'))

import numpy as np
import torch
from casf_sct.data.cohort import Cohort, _cut_plane, tile_context
from casf_sct.engine.evaluator import predict_tiled_slab_fusion
from casf_sct.engine.runtime import configure
from casf_sct.losses.counterfactual import preserve_batchnorm_stats, synthesize_counterfactual_mri
from casf_sct.metrics.image_metrics import evaluate, structural_scores
from casf_sct.models import CASFNet, build_model

EXPECTED_CHECKPOINTS = {
    'casf_net': 26_158_667,
    'ablation_wo_crca': 26_129_259,
    'ablation_wo_lrac': 26_133_891,
    'ablation_wo_dsrf': 26_139_065,
    'baseline_unetpp_pretrained': 26_084_881,
    'baseline_unetpp_scratch': 26_084_881,
    'baseline_aniso3d_resunet': 16_760_641,
}


class StandaloneReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()
        torch.set_num_threads(2)

    def test_dataset_integrity(self):
        cohort = Cohort()
        self.assertEqual(len(cohort.uids('train')), 160)
        self.assertEqual(len(cohort.uids('validation')), 28)
        self.assertEqual(len(cohort.uids('internal_test')), 42)
        self.assertEqual(len(cohort.uids('external_test')), 53)
        self.assertEqual(len(cohort.uids()), 283)

        centers = {row['center'] for row in cohort.index.values()}
        self.assertEqual(centers, {'Center A', 'Center C', 'Center J', 'Dongguan', 'Zhongshan'})

        # Verify all 1,132 standardized NIfTI volumes exist on disk
        for uid, row in cohort.index.items():
            for key in ('mri', 'ct', 'roi', 'ct_support'):
                self.assertTrue((cohort.data_dir / row['files'][key]).is_file(), f'Missing {uid}/{key}')

        # Spot-load one patient from each split
        for role in ('train', 'validation', 'internal_test', 'external_test'):
            uid = cohort.uids(role)[0]
            sample = cohort.load(uid)
            self.assertEqual(sample['mri'].dtype, np.float32)
            self.assertEqual(sample['reference'].dtype, np.float32)
            self.assertEqual(sample['roi'].dtype, bool)
            self.assertEqual(sample['reference_support'].dtype, bool)
            self.assertEqual(sample['affine_RAS_mm'].shape, (4, 4))
            self.assertTrue(np.isfinite(sample['mri']).all())
            self.assertTrue(sample['roi'].any())

    def test_checkpoints_and_forward_pass(self):
        cohort = Cohort()
        sample = cohort.load(cohort.uids('validation')[0])
        mri = sample['mri']
        nx, ny, nz = mri.shape
        z = nz // 2

        for stem, expected_params in EXPECTED_CHECKPOINTS.items():
            with self.subTest(checkpoint=stem), torch.inference_mode():
                ckpt_path = RELEASE / 'checkpoints' / f'{stem}.pt'
                self.assertTrue(ckpt_path.is_file(), f'Missing checkpoint: {ckpt_path}')
                payload = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = build_model(payload['config']).eval()
                model.load_state_dict(payload['model'])
                n_params = sum(p.numel() for p in model.parameters())
                self.assertEqual(n_params, expected_params)

                if stem == 'baseline_aniso3d_resunet':
                    tile = np.stack([
                        _cut_plane(mri, int(np.clip(k, 0, nz - 1)), nx // 2 - 32, ny // 2 - 32, 64, 0)
                        for k in range(z - 12, z + 12)
                    ])[None, None]
                    out = model(torch.from_numpy(tile).float())
                    self.assertEqual(tuple(out.shape), (1, 1, 24, 64, 64))
                else:
                    for flag, attr in [
                        ('use_crca', 'contrast_adapter'),
                        ('use_lrac', 'axial_context'),
                        ('use_dsrf', 'slab_fusion'),
                    ]:
                        self.assertEqual(getattr(model, attr) is not None, getattr(model.config, flag))
                    x0, y0 = (nx - 256) // 2, (ny - 256) // 2
                    tile = np.stack([
                        _cut_plane(mri, int(np.clip(k, 0, nz - 1)), x0, y0, 256, 0)
                        for k in range(z - 2, z + 3)
                    ])[None]
                    kw = tile_context(mri, model.config)(((z, y0, x0),), 'cpu')
                    out = model(torch.from_numpy(tile).float(), **kw)
                    expected_ch = 3 if model.config.use_dsrf else 1
                    self.assertEqual(tuple(out.shape), (1, expected_ch, 256, 256))
                self.assertTrue(torch.isfinite(out).all())

    def test_dsrf_gradient_isolation(self):
        model = CASFNet()
        x = torch.randn(2, 5, 64, 64)
        _, aux = model(x, z_extra=x[:, :4], return_aux=True)
        aux['neighbors'].abs().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.slab_fusion.parameters()))
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if not n.startswith('slab_fusion.')))

    def test_crca_counterfactual_and_clean_bn(self):
        x = torch.rand(2, 5, 64, 64)
        grid = torch.ones_like(x[:, :1], dtype=torch.bool)
        z = x[:, :4]
        a1, z1 = synthesize_counterfactual_mri(x, grid, z_extra=z, generator=torch.Generator().manual_seed(18))
        a2, z2 = synthesize_counterfactual_mri(x, grid, z_extra=z, generator=torch.Generator().manual_seed(18))
        self.assertTrue(torch.equal(a1, a2) and torch.equal(z1, z2))
        model = CASFNet().train()
        model(x, z, grid)
        before = {k: v.clone() for k, v in model.named_buffers()}
        with preserve_batchnorm_stats(model):
            model(a1, z1, grid).mean().backward()
        for k, v in model.named_buffers():
            self.assertTrue(torch.equal(v, before[k]), k)
        self.assertTrue(all(m.track_running_stats for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))

    def test_real_patient_inference_and_metrics(self):
        cohort = Cohort()
        # Pick the smallest external test volume for fast deterministic CPU end-to-end check
        smallest_uid = min(cohort.uids('external_test'), key=lambda u: np.prod(cohort.index[u]['shape_xyz']))
        sample = cohort.load(smallest_uid)
        payload = torch.load(RELEASE / 'checkpoints/casf_net.pt', map_location='cpu', weights_only=True)
        model = build_model(payload['config']).eval()
        model.load_state_dict(payload['model'])
        pred = predict_tiled_slab_fusion(
            model,
            sample['mri'],
            batch_size=8,
            device='cpu',
            tile_kwargs_builder=tile_context(sample['mri'], model.config),
        )
        self.assertEqual(pred.shape, sample['mri'].shape)
        self.assertEqual(pred.dtype, np.float32)
        self.assertTrue(np.isfinite(pred).all())
        scores = evaluate(sample['reference'], pred, sample['roi'], sample['reference_support'])
        struct = structural_scores(sample, pred)
        self.assertLess(scores['windowed']['MAE_HU'], 250.0)
        self.assertGreater(scores['SSIM'], 0.35)
        self.assertGreater(scores['PSNR_dB'], 18.0)
        self.assertGreater(struct['Gz_MAE_HU_per_mm'], 0.0)

    def test_tables_figures_and_report_present(self):
        summary_path = RELEASE / 'results/tables/tables_summary.json'
        self.assertTrue(summary_path.is_file())
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        self.assertEqual(len(summary['table6_paired_bootstrap']['rows']), 264)
        for fig in (
            'fig1_casf_overview',
            'fig2_module_mechanisms',
            'fig3_multicenter_quantitative',
            'fig4_accuracy_efficiency_coherence',
            'fig5_multicenter_triplanar_qualitative',
        ):
            for ext in ('.svg', '.pdf', '.png'):
                self.assertTrue((RELEASE / 'results/figures' / f'{fig}{ext}').is_file())
        self.assertTrue((RELEASE / 'CASF-Net头颈部多中心MRI至合成CT技术报告.docx').is_file())

    def test_clean_academic_naming(self):
        banned = (
            'planb', 'r2_method', 'r2_spec', 'local_ord_nonotch',
            'axial_persist_z2', 'slab_det', 'P8_Aniso3D', 'B0_CUDA',
            'DPMix_CUDA', 'OursMinusM1', 'OursMinusM2', 'OursMinusM3',
            'jssrmyy', 'takeover', 'cohort_b',
        )
        files = [RELEASE / 'README.md', RELEASE / 'data/manifest.json']
        for area in ('src', 'configs', 'scripts', 'results/tables'):
            files.extend(p for p in (RELEASE / area).rglob('*') if p.is_file() and p.suffix != '.pyc')
        for path in files:
            content = path.read_text(encoding='utf-8')
            low = content.casefold()
            for token in banned:
                self.assertNotIn(token.casefold(), low, f'Banned token {token!r} in {path}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
