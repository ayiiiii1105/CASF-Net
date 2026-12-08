"""Train a configured network on the self-contained local data/ cohort."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
RELEASE = Path(__file__).resolve().parents[1]
if str(RELEASE / 'src') not in sys.path:
    sys.path.insert(0, str(RELEASE / 'src'))

import numpy as np
import torch
import yaml
from casf_sct.data.cohort import Cohort, PatientBatches, sample_view
from casf_sct.engine.controller import PlateauEarlyStopController
from casf_sct.engine.evaluator import evaluate_cohort
from casf_sct.engine.runtime import configure
from casf_sct.losses.counterfactual import CounterfactualAcquisitionSampler
from casf_sct.losses.reconstruction import casf_training_step, masked_l1_loss
from casf_sct.models import build_model


def resolve_device(requested: str) -> str:
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return requested


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path, help='Model YAML config under configs/')
    p.add_argument('--output', required=True, type=Path, help='Directory for checkpoints and training log')
    p.add_argument('--device', default='auto', help='Compute device: auto, cuda, or cpu')
    p.add_argument('--data-dir', type=Path, default=None, help='Path to data/ directory (default: <repo>/data)')
    p.add_argument('--epochs', type=int, default=None, help='Optional max-epoch override (default: protocol.yaml)')
    p.add_argument('--val-interval', type=int, default=None, help='Optional validation interval override')
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    protocol = yaml.safe_load((RELEASE / 'configs/protocol.yaml').read_text(encoding='utf-8'))
    max_epochs = args.epochs if args.epochs is not None else int(protocol['max_epochs'])
    val_interval = args.val_interval if args.val_interval is not None else int(protocol['validation_interval'])

    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    seed = int(protocol['seed'])
    configure(seed)
    device = resolve_device(args.device)
    amp = device.startswith('cuda')

    cohort = Cohort(args.data_dir)
    model = build_model(cfg, initialize_encoder=True).to(device)
    config = getattr(model, 'config', None)
    sampler = CounterfactualAcquisitionSampler(seed, device) if config and config.use_crca else None

    slab = getattr(model, 'slab_fusion', None)
    head = list(slab.parameters()) if slab else []
    ids = {id(param) for param in head}
    trunk = [param for param in model.parameters() if id(param) not in ids]

    def make_optimizer(parameters):
        return torch.optim.AdamW(
            parameters,
            lr=protocol['learning_rate'],
            weight_decay=protocol['weight_decay'],
            fused=(amp and config is not None),
        )

    opt = make_optimizer(trunk)
    opts = [opt] + ([make_optimizer(head)] if head else [])
    scaler = torch.amp.GradScaler('cuda', enabled=amp) if amp else None
    controller = PlateauEarlyStopController()

    keys = []
    if config and config.use_crca:
        keys.append('in_grid')
    if config and config.use_lrac:
        keys.append('z_extra')
    if head:
        keys.extend(('y_slab', 'mask_slab'))

    batch_size = 8 if config else 2
    batches = PatientBatches(
        cohort,
        cohort.uids('train'),
        batch_size=batch_size,
        views=batch_size,
        block_patients=batch_size,
        size=256 if config else 192,
        depth=1 if config else 24,
        seed=seed,
        view_builder=partial(sample_view, config=config),
        extra_tensor_keys=keys,
    )

    history = []
    print(f"Training {cfg['model']} on device={device} (seed={seed}, max_epochs={max_epochs}) ...", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        for item in batches.epoch(epoch):
            batch = {k: v.to(device) for k, v in item.items() if isinstance(v, torch.Tensor)}
            for o in opts:
                o.zero_grad(set_to_none=True)
            if config:
                loss, adjacent = casf_training_step(model, batch, epoch, sampler)
            else:
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    pred = model(batch['x'])
                loss = masked_l1_loss(pred, batch['y'], batch['mask'])
                adjacent = None

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trunk, protocol['gradient_clip'], foreach=True)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trunk, protocol['gradient_clip'])
                opt.step()

            if adjacent is not None and torch.isfinite(adjacent):
                adjacent.backward()
                norm = torch.nn.utils.clip_grad_norm_(head, protocol['gradient_clip'], foreach=amp)
                if torch.isfinite(norm):
                    opts[1].step()

        torch.save(dict(config=cfg, epoch=epoch, model=model.state_dict()), out / 'last.pt')
        if epoch % val_interval == 0:
            records = evaluate_cohort(model, cohort, 'validation', device=device, save_predictions=False)
            mae = float(np.mean([r['windowed']['MAE_HU'] for r in records]))
            result = controller.observe(mae, epoch, opts)
            history.append({'epoch': epoch, 'validation_mae_hu': mae, **result})
            (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
            print(f'Epoch {epoch}: validation MAE {mae:.6f} HU (best={controller.best_mae:.6f} HU)', flush=True)
            if result['checkpoint_improved']:
                torch.save(dict(config=cfg, epoch=epoch, model=model.state_dict()), out / 'selected.pt')
            if result['stop']:
                print(f'Early stopping triggered at epoch {epoch}.', flush=True)
                break


if __name__ == '__main__':
    main()
