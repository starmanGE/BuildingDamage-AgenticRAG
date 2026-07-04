# AutCon: Automated Structural Damage Assessment via Virtual Reference Generation

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue)]()

An automated structural damage assessment pipeline powered by Stable Diffusion Inpainting.
It generates a "virtual reference" by erasing damage regions, then quantifies the
Damage Index (DI) by comparing the original and restored images.

## 🧠 Core Idea

```
Original ──[SD Inpainting erases damage]──→ Virtual Reference
   ↓                                              ↓
L1 + SSIM + LPIPS ──→ D_vis ──× damage weight × component weight──→ DI
```

## 📦 Dependencies

```bash
pip install torch diffusers lpips scikit-image opencv-python \
            pandas matplotlib seaborn scikit-learn tqdm pillow
```

## 🚀 Quick Start

```bash
python autcon_virtual_reference_generator.py \
    --img_dir ./data/images \
    --dmg_label_dir ./data/labels/damage \
    --comp_label_dir ./data/labels/component \
    --output_dir ./output
```

## 📁 Project Structure

```
.
├── autcon_virtual_reference_generator.py   # Main pipeline
├── data/
│   ├── images/                             # Input building images
│   ├── labels/
│   │   ├── damage/                         # YOLO-format damage labels
│   │   └── component/                      # YOLO-format component labels
│   └── ground_truth.csv                    # Human-annotated severity levels
├── output/                                 # Generated results
│   ├── Fig4_*_WITH_DI.svg                  # Quad panels with DI annotations
│   ├── Fig4_*_NO_DI.svg                    # Quad panels (clean)
│   ├── Final_Results.xlsx                  # Per-damage DI table
│   ├── Image_Processing_Timing.xlsx        # Runtime logs
│   ├── Runtime_Summary.xlsx                # Summary statistics
│   ├── Fig5_Confusion.svg                  # Confusion matrix
│   ├── Fig6_*.svg                          # Sensitivity curves
│   ├── Sensitivity_Source_Data.xlsx        # Sensitivity raw data
│   └── Confusion_Matrix_Data.xlsx          # Confusion matrix raw data
└── 001-upload/                             # Sample output SVGs
```

## 📊 Output Description

| File | Content |
|------|---------|
| `Fig4_*_WITH_DI.svg` | (a) Raw Input, (b) Semantic Masks with DI labels, (c) Virtual Reference, (d) Diff Heatmap |
| `Fig4_*_NO_DI.svg` | Same layout without DI text annotations |
| `Final_Results.xlsx` | Per-damage metrics: DI, Level, D_vis, R_geo, weights |
| `Fig5_Confusion.svg` | Confusion matrix between predicted and reference severity levels |
| `Fig6_*.svg` | Sensitivity analysis curves for each damage type weight |

## ⚙️ Configuration

All parameters are in the `DEFAULT_CONFIG` dictionary within the script.
Key settings you may want to calibrate for your own dataset:

- `init_weights` — per-damage-type importance weights
- `comp_weights` — per-component-type importance weights
- `thresholds` — DI thresholds for severity levels (L0–L3)
- `USE_MULTI_SEED_INPAINT` — enable multi-seed fusion for stability

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@article{autcon2025,
  title     = {AutCon: Automated Structural Damage Assessment via Virtual Reference Generation},
  author    = {},
  journal   = {},
  year      = {2025},
}
```
