<div align="center">

<h1>Make Segmenters Robust Again:<br>One Input Corrector for Many Frozen Models Across Unseen Domains</h1>

<p>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <img src="assets/overview.jpg" alt="ICE Overview" width="100%">
</p>

<p><em>
  <b>ICE</b> decouples imaging-shift adaptation from individual predictor weights into the shared input space.
  Trained once per task with heterogeneous frozen representative experts, a single input corrector directly transfers to diverse unseen frozen segmentation models without modifying their weights or inference pipelines.
</em></p>

</div>

---

## Highlights

- **Shared Input-Space Adaptation:** Operates directly in pixel space before each downstream model's native preprocessing, leaving all deployed segmentation experts completely frozen (`0` parameter updates, `8.78 ms` per image on a single GPU).
- **Two-Stage Disentangled & Multi-Expert Calibration:**
  1. **Stage 1 (Reference Pretraining):** Disentangles spatial structure ($E_s$) from imaging appearance ($E_a$) using a spatially gated scale-and-shift modulated decoder ($D$) and selects a fixed primary-source reference code ($r$).
  2. **Stage 2 (Multi-Expert Calibration):** Freezes $E_s, E_a, r$ and calibrates only the shared decoder $D$ and input-adaptive blending gate $\alpha(x)$ via exact **MGDA** across heterogeneous frozen representative experts.
- **Broad Cross-Domain & Cross-Architecture Reuse:** Improves **132 of 136** external domain-expert combinations across **39** held-out static and video expert configurations spanning **three ultrasound tasks** (cardiac, breast, thyroid) and **natural-image RGB salient object detection (SOD)**.
- **Plugin-Ready Expert Interface:** No third-party segmentation model repositories are bundled. Wrap any frozen PyTorch / TorchScript predictor in a 10-line [`FrozenExpert`](ice/experts.py) adapter to calibrate or evaluate immediately.

---

## Installation

```bash
git clone https://github.com/PXinTao/ICE.git
cd ICE
conda create -n ice python=3.10 -y
conda activate ice
pip install -r requirements.txt
```

---

## Data Preparation

### Public Datasets

- **Cardiac Ultrasound:** [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) &middot; [CardiacUDA (Cardiac R / G)](https://github.com/xmed-lab/GraphEcho) &middot; [EchoNet-Dynamic](https://echonet.github.io/dynamic/) &middot; [EchoNet-Pediatric](https://echonet.github.io/pediatric/)
- **Breast Ultrasound:** [BUS-BRA](https://zenodo.org/records/8231412) &middot; [BUSIS](https://doi.org/10.3390/healthcare10040729) &middot; [BUSI](https://doi.org/10.1016/j.dib.2019.104863) &middot; [UDIAT](https://helward.mmu.ac.uk/STAFF/M.Yap/dataset.php) &middot; [FOCUS-7D (Breast₁ / Breast₂)](https://doi.org/10.5281/zenodo.21806452)
- **Thyroid Ultrasound:** [DDTI](https://doi.org/10.1117/12.2073532) &middot; [TN3K](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation) &middot; [FOCUS-7D (Thyroid₁ / Thyroid₂)](https://doi.org/10.5281/zenodo.21806452)
- **Salient Object Detection (RGB):** [DUTS (DUTS-TR / DUTS-TE)](https://saliencydetection.net/duts/) &middot; [PASCAL-S](https://openaccess.thecvf.com/content_cvpr_2014/html/Li_The_Secrets_of_2014_CVPR_paper.html) &middot; [ECSSD](http://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/dataset.html) &middot; [DUT-OMRON](https://saliencydetection.net/dut-omron/) &middot; [HKU-IS](https://openaccess.thecvf.com/content_cvpr_2015/html/Li_Visual_Saliency_Based_2015_CVPR_paper.html)

### Folder Layout

Organize each domain folder with matched image and binary mask stems:

```text
data/
├── primary_source/             # Primary labeled source domain (used to compute reference code r)
│   ├── images/
│   │   ├── case_0001.png
│   │   └── ...
│   └── masks/
│       ├── case_0001.png
│       └── ...
├── aux_source/                 # Optional auxiliary source domain (masks optional in Stage 1)
│   ├── images/
│   └── masks/
└── external_test/              # Unseen external domain for inference / evaluation
    ├── images/
    └── masks/
```

---

## Plugging In Frozen Experts

ICE intentionally avoids bundling third-party segmentation architectures. To calibrate Stage 2 or evaluate held-out models, wrap any frozen PyTorch model in a small module (e.g., `my_experts.py`):

```python
import torch
from ice.experts import TorchModuleExpert

def build_my_unet():
    model = load_my_pretrained_unet("checkpoints/unet.pth")
    return TorchModuleExpert(
        name="unet",
        model=model,
        input_size=256,
        in_channels=3,                       # automatically adapts 1-ch ultrasound if needed
        mean=(0.485, 0.456, 0.406),          # keep each expert's native preprocessing intact
        std=(0.229, 0.224, 0.225),
    )
```

You can also subclass [`FrozenExpert`](ice/experts.py) directly for custom preprocessing or pass exported TorchScript models via `torchscript:/path/to/model.ts`.

---

## Quickstart

### 1. Stage 1 — Reference Pretraining ($G_0$)

```bash
# Ultrasound (Cardiac / Breast / Thyroid)
python train_stage1.py \
  --config configs/ultrasound.yaml \
  --primary-dir data/primary_source \
  --aux-dir data/aux_source \
  --output-dir runs/ultrasound_stage1

# Natural-Image RGB SOD
python train_stage1.py \
  --config configs/rgb_sod.yaml \
  --primary-dir data/DUTS-TR \
  --aux-dir data/PASCAL-S \
  --output-dir runs/sod_stage1
```

This saves the EMA checkpoint `stage1_final.pt` together with the fixed primary-source reference appearance code $r$.

### 2. Stage 2 — Multi-Expert MGDA Calibration

Pass two or more heterogeneous frozen representative experts via `--experts`:

```bash
python train_stage2.py \
  --config configs/ultrasound.yaml \
  --stage1-ckpt runs/ultrasound_stage1/stage1_final.pt \
  --primary-dir data/primary_source \
  --aux-dir data/aux_source \
  --experts my_experts:build_cnn my_experts:build_transformer my_experts:build_mamba \
  --output-dir runs/ultrasound_ice
```

Only the shared decoder $D$ and input-adaptive blending gate $\alpha(x)$ are updated; all encoder weights, BatchNorm statistics, and expert weights remain strictly frozen. The final calibrated EMA checkpoint is saved to `runs/ultrasound_ice/ice_final.pt`.

### 3. Inference — Correct Unseen-Domain Images

```bash
python infer.py \
  --checkpoint runs/ultrasound_ice/ice_final.pt \
  --input data/external_test/images \
  --output outputs/external_corrected \
  --save-alpha-csv outputs/external_alpha.csv
```

Single-image inference is also supported by passing an image file path to `--input` and `--output`.

### 4. Evaluate Held-Out Frozen Experts (`Raw` vs. `+ICE`)

```bash
python eval_experts.py \
  --checkpoint runs/ultrasound_ice/ice_final.pt \
  --data-dir data/external_test \
  --experts my_experts:build_heldout_a my_experts:build_heldout_b
```

---

## License

This project is released under the [MIT License](LICENSE).
