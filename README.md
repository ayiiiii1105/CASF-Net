# CASF-Net

CASF-Net synthesizes CT from thick-slice head-and-neck MRI. Its 2.5D network combines local relative contrast adaptation (CRCA), long-range axial context (LRAC), and overlapping slab fusion (DSRF). This repository contains the training and evaluation code, model configurations, and seven trained checkpoints.

## Installation

Run the following commands in a Python 3.10 or later environment:

```bash
git clone https://github.com/ayiiiii1105/CASF-Net.git
cd CASF-Net
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Check the main model

Run this Python example from the repository root. It loads the trained weights on CPU and performs one forward pass using synthetic input.

```python
import torch
from casf_sct.models import build_model

checkpoint = torch.load("checkpoints/casf_net.pt", map_location="cpu", weights_only=True)
model = build_model(checkpoint["config"]).eval()
model.load_state_dict(checkpoint["model"])

with torch.inference_mode():
    local = torch.rand(1, 5, 64, 64)
    distant = torch.rand(1, 4, 64, 64)
    output = model(local, z_extra=distant)

assert output.shape == (1, 3, 64, 64)
assert torch.isfinite(output).all()
```

## Checkpoints

Each checkpoint in `checkpoints/` has a corresponding YAML file in `configs/`.

| Model | Checkpoint |
| --- | --- |
| Full CASF-Net | `casf_net.pt` |
| Without CRCA | `ablation_wo_crca.pt` |
| Without LRAC | `ablation_wo_lrac.pt` |
| Without DSRF | `ablation_wo_dsrf.pt` |
| Anisotropic 3D ResUNet | `baseline_aniso3d_resunet.pt` |
| U-Net++ with encoder pretraining | `baseline_unetpp_pretrained.pt` |
| U-Net++ trained from scratch | `baseline_unetpp_scratch.pt` |

## Training and evaluation

The scripts expect a prepared data directory containing `manifest.json`. Each entry in its `cases` list specifies a `case_uid`, `center`, split (`role`), and a `files` mapping with relative paths to four aligned NIfTI volumes: `mri`, `ct`, `roi`, and `ct_support`. The study used a 1 × 1 × 3 mm MRI grid. Replace `PATH_TO_DATA` below with the prepared directory.

```bash
python scripts/train.py --config configs/casf_net.yaml --data-dir PATH_TO_DATA --output runs/casf_net
python scripts/evaluate.py --checkpoint checkpoints/casf_net.pt --data-dir PATH_TO_DATA --cohort external_test --output runs/external_test
```

Clinical imaging, radiotherapy data, and the study case manifest are not distributed. The public MRI–CT data used in the study are available from [SynthRAD2025](https://doi.org/10.5281/zenodo.14918088). The full release test suite also expects study data and results; use the CPU example above to check the public checkpoint independently.

