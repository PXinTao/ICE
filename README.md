<div align="center">

<h1>Make Models Robust Again</h1>
<h3>ICE: Input-Space Calibration for Frozen Segmentation Models Across Unseen Domains</h3>

<p>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <img src="assets/overview.jpg" alt="ICE Overview" width="100%">
</p>

<p><em>Stop chasing a shrinking intersection across domains. Unify them at the input.</em></p>

</div>

## Why ICE?

Most domain generalization methods force every predictor to passively search for a domain-invariant *intersection* in feature space. As clinical scanners, centers, and protocols diversify, that intersection tends to shrink, trading away discriminative detail while making every new model re-solve the exact same shift independently.

**ICE flips the paradigm (`N domains -> 1 unified input -> N frozen models`).** Instead of settling for a shrinking intersection inside individual weights, ICE proactively unifies shifted images in a shared, task-calibrated input space before inference, with zero weight updates and zero test-time optimization. Across four tasks (cardiac, breast, and thyroid ultrasound + natural-image RGB SOD), ICE improves **132/136** external combinations across 39 held-out architectures, and under strict three-way domain separation across 21 cross-source breast experts (including 11 third-party checkpoints), fixed ICE improves **60/63 (+13.74 pp)** unseen pairs. Together, these results offer initial evidence that externalizing domain shift into a shared input layer is practically viable in the wild.

## Installation

```bash
git clone https://github.com/PXinTao/ICE.git
cd ICE
conda create -n ice python=3.10 -y
conda activate ice
pip install -r requirements.txt
```

## Data

### Public Datasets

- **Cardiac Ultrasound:** [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) &middot; [CardiacUDA (Cardiac R / G)](https://github.com/xmed-lab/GraphEcho) &middot; [EchoNet-Dynamic](https://echonet.github.io/dynamic/) &middot; [EchoNet-Pediatric](https://echonet.github.io/pediatric/)
- **Breast Ultrasound:** [BUS-BRA](https://zenodo.org/records/8231412) &middot; [BUSIS](https://doi.org/10.3390/healthcare10040729) &middot; [BUSI](https://doi.org/10.1016/j.dib.2019.104863) &middot; [UDIAT](https://helward.mmu.ac.uk/STAFF/M.Yap/dataset.php) &middot; [FOCUS-7D (Breast₁ / Breast₂)](https://doi.org/10.5281/zenodo.21806452)
- **Thyroid Ultrasound:** [DDTI](https://doi.org/10.1117/12.2073532) &middot; [TN3K](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation) &middot; [FOCUS-7D (Thyroid₁ / Thyroid₂)](https://doi.org/10.5281/zenodo.21806452)
- **Salient Object Detection (RGB):** [DUTS (DUTS-TR / DUTS-TE)](https://saliencydetection.net/duts/) &middot; [PASCAL-S](https://openaccess.thecvf.com/content_cvpr_2014/html/Li_The_Secrets_of_2014_CVPR_paper.html) &middot; [ECSSD](http://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/dataset.html) &middot; [DUT-OMRON](https://saliencydetection.net/dut-omron/) &middot; [HKU-IS](https://openaccess.thecvf.com/content_cvpr_2015/html/Li_Visual_Saliency_Based_2015_CVPR_paper.html)

### Folder Layout

Organize each domain folder with matched image and binary mask stems:

```text
data/
├── primary_source/   # Primary labeled source domain (defines reference code r)
│   ├── images/
│   └── masks/
├── aux_source/       # Optional auxiliary source domain (masks optional in Stage 1)
│   ├── images/
│   └── masks/
└── external_test/    # Unseen external domain for inference / evaluation
    ├── images/
    └── masks/
```

## Plugging In Frozen Experts

No third-party model repositories are bundled. Wrap any frozen PyTorch model in a small module (e.g., `my_experts.py`), subclass [`FrozenExpert`](ice/experts.py), or pass TorchScript models via `torchscript:/path/to/model.ts`:

```python
from ice.experts import TorchModuleExpert

def build_my_unet():
    model = load_my_pretrained_unet("checkpoints/unet.pth")
    return TorchModuleExpert(
        name="unet",
        model=model,
        input_size=256,
        in_channels=3,                       # adapts 1-ch ultrasound automatically
        mean=(0.485, 0.456, 0.406),          # preserves native preprocessing
        std=(0.229, 0.224, 0.225),
    )
```

## Quickstart

### 1. Stage 1: Reference Pretraining ($G_0$)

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

### 2. Stage 2: Multi-Expert MGDA Calibration

```bash
python train_stage2.py \
  --config configs/ultrasound.yaml \
  --stage1-ckpt runs/ultrasound_stage1/stage1_final.pt \
  --primary-dir data/primary_source \
  --aux-dir data/aux_source \
  --experts my_experts:build_cnn my_experts:build_transformer my_experts:build_mamba \
  --output-dir runs/ultrasound_ice
```

Only the shared decoder $D$ and input-adaptive blending gate $\alpha(x)$ are updated; encoders, BatchNorm statistics, and expert weights stay frozen.

### 3. Inference on Unseen Domains

```bash
python infer.py \
  --checkpoint runs/ultrasound_ice/ice_final.pt \
  --input data/external_test/images \
  --output outputs/external_corrected \
  --save-alpha-csv outputs/external_alpha.csv
```

### 4. Evaluate Held-Out Frozen Experts (`Raw` vs. `+ICE`)

```bash
python eval_experts.py \
  --checkpoint runs/ultrasound_ice/ice_final.pt \
  --data-dir data/external_test \
  --experts my_experts:build_heldout_a my_experts:build_heldout_b
```

## License

This project is released under the [MIT License](LICENSE).
