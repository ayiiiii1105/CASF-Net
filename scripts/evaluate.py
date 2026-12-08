"""Full-grid inference and patient-equal evaluation on the local data/ cohort."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
RELEASE = Path(__file__).resolve().parents[1]
if str(RELEASE / 'src') not in sys.path:
    sys.path.insert(0, str(RELEASE / 'src'))

import torch
from casf_sct.data.cohort import Cohort
from casf_sct.engine.evaluator import evaluate_cohort, summarize_records
from casf_sct.engine.runtime import configure
from casf_sct.models import build_model


def resolve_device(requested: str) -> str:
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return requested


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='Path to model .pt checkpoint')
    p.add_argument('--cohort', required=True, choices=['validation', 'internal_test', 'external_test'])
    p.add_argument('--output', required=True, type=Path, help='Directory for metrics, summary, and predictions')
    p.add_argument('--device', default='auto', help='Compute device: auto, cuda, or cpu')
    p.add_argument('--data-dir', type=Path, default=None, help='Path to data/ directory (default: <repo>/data)')
    p.add_argument('--batch-size', type=int, default=None, help='Tile batch size override')
    p.add_argument('--max-cases', type=int, default=None, help='Optional cap on evaluated cases for quick verification')
    p.add_argument('--no-save-predictions', action='store_true', help='Skip writing per-case .npy prediction volumes')
    args = p.parse_args()

    configure()
    device = resolve_device(args.device)
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = build_model(weights['config'])
    model.load_state_dict(weights['model'])

    cohort = Cohort(args.data_dir)
    print(f"Evaluating {weights['config']['model']} on {args.cohort} using device={device} ...", flush=True)
    scores = evaluate_cohort(
        model,
        cohort,
        args.cohort,
        device=device,
        output=out,
        batch_size=args.batch_size,
        max_cases=args.max_cases,
        save_predictions=not args.no_save_predictions,
        verbose=True,
    )
    summary = {
        'model': weights['config']['model'],
        'checkpoint': str(args.checkpoint),
        'cohort': args.cohort,
        'device': device,
        **summarize_records(scores),
    }
    (out / 'metrics.json').write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    ov = summary['overall']['metrics']
    print(f"\n=== Summary ({summary['model']} | {args.cohort} | n={summary['overall']['patients']}) ===")
    print(
        f"MAE: {ov['MAE_HU']['mean']:.2f} +/- {ov['MAE_HU']['sd']:.2f} HU | "
        f"RMSE: {ov['RMSE_HU']['mean']:.2f} +/- {ov['RMSE_HU']['sd']:.2f} HU | "
        f"PSNR: {ov['PSNR_dB']['mean']:.2f} +/- {ov['PSNR_dB']['sd']:.2f} dB | "
        f"nRMSE: {ov['nRMSE']['mean']:.4f} | "
        f"SSIM: {ov['SSIM']['mean']:.4f} +/- {ov['SSIM']['sd']:.4f} | "
        f"Gz: {ov['Gz_MAE_HU_per_mm']['mean']:.2f} HU/mm"
    )
    print(f"Saved metrics.json and summary.json to {out}", flush=True)


if __name__ == '__main__':
    main()
