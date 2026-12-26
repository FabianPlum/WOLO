[![Project Page](https://img.shields.io/badge/Project%20Page-fabianplum.github.io%2FWOLO-0f766e?style=flat)](https://fabianplum.github.io/WOLO/)
[![Interactive Story](https://img.shields.io/badge/Interactive-Paper%20Walkthrough-1d4ed8?style=flat)](https://fabianplum.github.io/WOLO/story.html)
[![License: MIT](https://img.shields.io/github/license/FabianPlum/WOLO.svg?style=flat)](LICENSE)
[![Python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![Zenodo](https://img.shields.io/badge/Zenodo-Datasets%20%26%20Models-1682d4?style=flat)](https://zenodo.org/records/11167521)

# WOLO — Wilson Only Looks Once

**Estimating ant body mass from reference-free images using deep neural networks**

by [Fabian Plum](https://fabianplum.com/), Lena Plum, Corvin Bischoff & [David Labonte](https://www.imperial.ac.uk/people/d.labonte)

**[Project & Paper Page](https://fabianplum.github.io/WOLO/)** · **[Interactive Walkthrough](https://fabianplum.github.io/WOLO/story.html)** · **[Manuscript (PDF)](https://fabianplum.github.io/WOLO/assets/WOLO_manuscript.pdf)** · **[Supplementary Information (PDF)](https://fabianplum.github.io/WOLO/assets/WOLO_Supplementary_Information.pdf)** · **[Zenodo Datasets](https://zenodo.org/records/11167521)**

---

![](images/atta_colony_1-50mg_render_alpha.png)

*Rendered colony of polymorphic leaf-cutter ant workers (Atta vollenweideri), digitised with [scAnt](https://github.com/evo-biomech/scAnt), rigged and rendered in [Blender](https://www.blender.org/), with synthetic training datasets generated using [replicAnt](https://github.com/evo-biomech/replicAnt) in Unreal Engine.*

---

## What's New (2026 Update)

Explore the full **[WOLO Paper & Project Page](https://fabianplum.github.io/WOLO/)** (interactive benchmark explorer, full-resolution figures, plain-language metric guide, and recommended deployment workflow) or walk through the **[6-Scene Animated Paper Story](https://fabianplum.github.io/WOLO/story.html)**.

- **Biologist-first paper & project page:** Rewrote the manuscript ([PDF](https://fabianplum.github.io/WOLO/assets/WOLO_manuscript.pdf)) and [paper page](https://fabianplum.github.io/WOLO/) for ant and behavioural ecology researchers, adding a plain-language metric guide (`dex`, `GMFE`, `MAPE`/`MedAPE`, `R²`, `W1`/`KS`/colony biomass, scale slope `β`, and `ID`/`LOEO`/`LMO`/`Test-B`).
- **Clear recommendation for foraging workflows:** Drop-in recipe for [OmniTrax](https://github.com/FabianPlum/omni_trax) + released **`ConvNeXt-Tiny` (DINOv3, `photo_gray`, real-only)** weights with `≥20`-frame track-median aggregation (`13.9%` MAPE / `0.060 dex` ≈ ±15% full-track 5-fold ensemble; `−3.9%` foraging-arena colony biomass error; `6.5–8.7 ms/frame` live single-fold inference).
- **Unambiguous synthetic data (*replicAnt*) verdict:** Clarified that the top foraging-arena model uses **real data only**, while pinpointing where 35% *replicAnt* synthetic data deliver major gains (missing substrates `LOEO → Test-B`: `0.076 → 0.065 dex`, *p* = `0.033`; missing size classes `LMO → Test-B`: `0.099 → 0.073 dex`; zero-real-data species bootstrapping: `R² = 0.497`).
- **136-run individual-disjoint benchmark & updated checkpoints:** Strict `ant_id`-grouped evaluation across 8 vision backbones and 6 objectives, with 5-fold weights prepared for Zenodo release.

---

## Overview

Objects that scale isometrically appear identical across magnifications, making reference-free visual size estimation ill-posed. Polymorphic workers of the leaf-cutter ant *Atta vollenweideri* break this symmetry: across more than **two orders of magnitude in body mass (0.4–59 mg)**, their body proportions vary allometrically with size.

Inspired by E. O. Wilson's visual size-classification experiments, **WOLO (*Wilson Only Looks Once*)** is an end-to-end dataset suite, benchmark, and modelling framework for predicting continuous worker body mass directly from reference-free **128 × 128 px** image cutouts. Explore the interactive benchmark tables, figures, and animated paper walkthrough on the **[WOLO project page](https://fabianplum.github.io/WOLO/)**.

### Highlights

- **Curated multi-domain datasets:** `3.0M` synchronised multi-camera real cutouts (*MultiCamAnts*: 100 weighed workers across 3 cameras and 5 substrates), `1.63M` synthetic *replicAnt* cutouts generated from photogrammetric digital twins, and two external out-of-distribution (OOD) benchmarks (*Test-A* and the crowded *Test-B* foraging trail, $n = 153$ workers).
- **Strict individual-disjoint evaluation:** All video frames are grouped strictly by individual worker (`ant_id`) across 5-fold unseen-individual (ID), 5-fold leave-one-environment-out (LOEO), leave-mass-classes-out (LMO), and zero-shot OOD protocols.
- **In-rig & unseen-substrate accuracy:** *ConvNeXt-Tiny* (ImageNet-22k) trained with scale-symmetric $\log_{10}$-Huber loss achieves **0.071 dex** (`18.7%` MAPE, $R^2_{\log_{10}} = 0.964$) on unseen individuals and **0.069 dex** ($R^2_{\log_{10}} = 0.961$) on unseen substrates (5-fold pooled, $n = 100$).
- **Zero-shot colony biomass recovery (Real data only):** Self-supervised *ConvNeXt-Tiny* (DINOv3) trained on **real footage only** with photometric and greyscale augmentation (`photo_gray`) reaches **0.070 ± 0.008 dex** across folds on crowded OOD foraging trails (*Test-B*); its 5-fold ensemble reaches **0.060 dex** (≈ ±15% fold error; `6.7%` median error, `13.9%` MAPE, $R^2_{\log_{10}} = 0.870$) and recovers total colony biomass to within **−3.9%**.
- **Outperforms human annotators in real time:** Evaluated strictly on single raw frames, WOLO achieves **65.4%** 5-class survey-mix accuracy (**76.5%** on OOD *Test-B*, **88.9%** with track-median aggregation) versus **39.8%** for all human participants ($n = 14$) and **45.3%** for experts, while running ~1,000× faster (~6.5 ms/frame).

WOLO predictions integrate directly with [OmniTrax](https://github.com/FabianPlum/omni_trax) for combined multi-animal tracking, pose estimation, and continuous body-mass estimation:

![](images/DARK-MODE_2019-08-03_bramble-left-demo.gif)

---

## Recommended Model & Workflow for Foraging Studies

To drop WOLO directly into your ant foraging pipeline without sifting through all 136 benchmark runs, start with the default recipe below and adapt only when your camera setup or species differs:

| Study Scenario | Architecture | Training Style & Data | Usage Mode & Expected Accuracy |
| :--- | :--- | :--- | :--- |
| **Default: Dense foraging arenas / uncalibrated trails** | **ConvNeXt-Tiny (DINOv3)** | `log10-Huber` (`δ=0.08`) + `photo_gray` on **real footage only** (`128×128 px`) | Track via [OmniTrax](https://github.com/FabianPlum/omni_trax) & take **median over ≥20 frames** (~0.67 s at 30 fps = 94% of full-track gain). **Full-track 5-fold ensemble**: **0.060 dex (±15%)**, 6.7% median, 13.9% MAPE, **−3.9% colony biomass** (20 frames: 0.073 dex per fold). **Single fold**: 0.070 dex, **6.5–8.7 ms/frame**. |
| **Controlled lab arena** (fixed camera & light) | **ConvNeXt-Tiny (IN-22k)** or **DINOv3 (`224×224`)** | `log10-Huber` + `standard` on **real footage only** | Per-track median (≥20 frames). `128²` IN-22k: **0.069–0.071 dex** (~19% MAPE, $R^2 > 0.96$). `224²` DINOv3 (f0): **0.053 dex** (11.7% MAPE, $R^2 = 0.982$). |
| **Variable camera height / zoom drift** | **ConvNeXt-Tiny (DINOv3)** | Fine-tune with `scale_mild` (`[0.9, 1.1]×`) or `scale_strong` (`[0.5, 2.0]×`) | Cuts zoom sensitivity 3× (`β`: `~2.0 → +0.66`, `0.060 dex` ID) or eliminates it (`β = +0.08` under `scale_strong`). |
| **Missing substrates, size gaps, or new species** | **ConvNeXt-Tiny (DINOv3)** | Mix **35% clutter-matched *replicAnt*** renders (`synth_standard`/`all`), or `synth-only` bootstrap | Cuts unseen-substrate OOD error (**0.076 → 0.065 dex**, *p* = 0.033) & missing-size OOD error (**0.099 → 0.073 dex**); `synth-only` gives a zero-shot starter ($R^2 = 0.497$) from ~20 *scAnt* 3D scans. |

### Does the Best Model Use Synthetic (*replicAnt*) Data?

**No — our single highest-scoring foraging-arena model (`ConvNeXt-Tiny` DINOv3 + `photo_gray`, `13.9%` MAPE / `0.060 dex`) is trained on real *MultiCamAnts* imagery only.** When you already have full multi-substrate real footage, photometric + greyscale jitter alone suffices.

However, in the **data-scarcity scenarios that most often bottleneck field biology labs**, mixing **35% *replicAnt* synthetic renders** delivers substantial, verified gains:

1. **Missing recording backgrounds (5-fold LOEO → OOD *Test-B*):** Cuts dense foraging-arena error from `0.076` to **`0.065 dex`** (`16.5% → 14.4%` MAPE, colony biomass error `−11.4% → −6.9%`, paired Wilcoxon *p* = 0.033) — outperforming LOEO `photo_gray` (`0.069 dex`). While pooled in-rig LOEO stays unchanged (`0.090` vs. `0.090 dex`), Fold-0 *dry leaves* drops from `0.059` to `0.045–0.048 dex` under `synth_simple`/`synth_standard` (`synth_all`: `0.061 dex`).
2. **Missing body-size classes (LMO → OOD *Test-B*):** When 4 intermediate mass bins are absent from real training video, adding *replicAnt* drops foraging-arena error from `0.099` to **`0.073 dex`** (`24.5% → 17.6%` MAPE) and lifts $R^2_{\log_{10}}$ from `0.790` to **`0.860`**.
3. **Stability under `standard` augmentation (5-fold ID → *Test-B*):** Cuts cross-fold OOD SD **3.0×** (`0.068 → 0.023 dex`), trims unseen-ID error (`0.081 → 0.073 dex`, `+0.6%` biomass), and highlights that clutter density matters (`synth_standard` `0.071` vs. stripped `synth_simple` `0.117 dex`).
4. **Bootstrapping a new species with zero real training videos (`synth-only`):** Trained *exclusively* on 3D *scAnt* + *replicAnt* digital twins (zero real ants seen), `ConvNeXt-D3` still transfers zero-shot to the dense foraging arena (`0.194 dex`, $R^2 = 0.497$, $\beta = +0.07$).

### How to Read the Metrics (Plain-Language Guide)

| Metric / Split | What It Measures | How to Read It in a Foraging Study |
| :--- | :--- | :--- |
| **`log10 MAE` [dex] & `GMFE`** ↓ | Average error in base-10 log mass | Treats a 1 mg minim and a 50 mg major equally. Convert via $10^{\text{dex}}$: **`0.060 dex` ≈ ±15%** (`1.15×`), `0.08 dex` ≈ ±20%, `0.15 dex` ≈ ±41%. |
| **`MAPE` / `MedAPE` [%]** ↓ | Mean / median percentage error | In the dense foraging arena, a typical worker is off by **6.7% (`MedAPE`)**; rare occluded frames lift the mean (`MAPE`) to **13.9%**. |
| **`R²_log10` & `5-class ACC`** ↑ | Log-mass variance explained & caste-bin match | `1.00` = balance match (`0.87–0.96` = tight tracking across 0.4–59 mg). `5-class ACC` = exact match to Wilson's 5 caste bins. |
| **`W1`, `KS`, & `Biomass err.`** | Colony size–frequency recovery | `W1` = curve shift (dex); `KS` *p* > 0.05 = statistically indistinguishable shape; `Biomass err.` = total foraging mass accuracy (**−3.9%**). |
| **Scale slope `β`** | Sensitivity to digital crop zoom (`0.6–1.6×`) | `β = 3` (volume ruler), `β = 2` (2D pixel-area ruler), **`β = 0` (pure shape/allometry reader immune to camera distance)**. |
| **`ID` / `LOEO` / `LMO` / `Test-B`** | Four strictly unseen-ant test splits | **ID**: new ants on known lab substrates; **LOEO**: unseen substrate; **LMO**: 4 missing size bins; **Test-B**: zero-shot transfer to a dense planar top-down laboratory foraging arena (unseen colony and camera). |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/FabianPlum/WOLO.git
cd WOLO

conda create -n wolo python=3.11 -y
conda activate wolo

# Install PyTorch (select the CUDA wheel matching your GPU) + dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install timm numpy pandas scipy opencv-python matplotlib
```

### 2. Single-Cutout Inference

```python
import cv2
import torch
from wolo_v2.models import build_model, WoloLoss

# ConvNeXt-Tiny (DINOv3, photo_gray): strongest zero-shot transfer to foraging trails
model, mean, std = build_model("convnext_tiny_dinov3", "log_huber", img_size=128)
ckpt = torch.load("path/to/checkpoint/best.pt", map_location="cpu")
model.load_state_dict(ckpt["model"])
model.eval()
decoder = WoloLoss("log_huber")

# Reference-free 128x128 px RGB cutout of a single worker
img = cv2.cvtColor(cv2.imread("ant_cutout.png"), cv2.COLOR_BGR2RGB)
x = torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.0
x = (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)

with torch.no_grad():
    mass_mg = decoder.predict_mass_mg(model(x)).item()
print(f"Predicted body mass: {mass_mg:.1f} mg")
```

### 3. Training & Benchmark Reproduction

```bash
# Train ConvNeXt-Tiny (DINOv3, photo_gray) across all five individual-disjoint ID folds
for k in 0 1 2 3 4; do
  python -m wolo_v2.train \
    --run_name id_fold_${k}_convnextD3_photo_gray \
    --backbone convnext_tiny_dinov3 --loss log_huber \
    --split_type id --fold fold_${k} --aug photo_gray \
    --img_size 128 --epochs 20 --batch_size 256 --lr 1e-4 \
    --eval_scale_response --save_preds
done

# Leave-one-environment-out (e.g. held-out dry leaves substrate)
python -m wolo_v2.train \
  --run_name loeo_dry-leaves_convnextD3 \
  --backbone convnext_tiny_dinov3 --split_type loeo --fold loeo_dry-leaves

# Pool out-of-fold predictions, compute bootstrap CIs & paired tests, and evaluate vs humans
python -m wolo_v2.build_paper_tables
python -m wolo_v2.eval_vs_humans
```

---

## Datasets, 3D Models & Checkpoints

All image datasets, photogrammetric 3D meshes, trained model checkpoints, and full supplementary metric tables are archived on Zenodo under **CC-BY 4.0**:

| Resource | Description | Zenodo Archive |
| :--- | :--- | :--- |
| **Datasets** | *MultiCamAnts*, *Test-A*, *Test-B*, and *replicAnt* synthetic cutout pools | [10.5281/zenodo.11167521](https://zenodo.org/records/11167521) |
| **3D Photogrammetric Models** | Textured *scAnt* digital twins of scanned *Atta vollenweideri* workers | [10.5281/zenodo.11167946](https://zenodo.org/records/11167946) |
| **Trained Checkpoints** | Model weights for the benchmarked backbones and 5-fold splits | [10.5281/zenodo.14746456](https://zenodo.org/records/14746456) |
| **Supplementary Tables** | Complete per-run, per-fold, and per-protocol evaluation tables | [10.5281/zenodo.14747391](https://zenodo.org/records/14747391) |

### Example Synthetic Samples (*replicAnt*)

Generated from photogrammetric 3D models digitised with [scAnt](https://github.com/evo-biomech/scAnt) and rendered across randomised substrates and lighting using [replicAnt](https://doi.org/10.1038/s41467-023-42898-9):

<table style="padding:10px">
  <tr>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00000.JPG" width="320" alt="Synthetic Atta vollenweideri sample 1"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00002.JPG" width="320" alt="Synthetic Atta vollenweideri sample 2"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00003.JPG" width="320" alt="Synthetic Atta vollenweideri sample 3"></td>
  </tr>
  <tr>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00004.JPG" width="320" alt="Synthetic Atta vollenweideri sample 4"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00005.JPG" width="320" alt="Synthetic Atta vollenweideri sample 5"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00006.JPG" width="320" alt="Synthetic Atta vollenweideri sample 6"></td>
  </tr>
  <tr>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00007.JPG" width="320" alt="Synthetic Atta vollenweideri sample 7"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00009.JPG" width="320" alt="Synthetic Atta vollenweideri sample 8"></td>
    <td><img src="images/Pretty_samples/Atta-vollenweideri-synth-equilised-histograms-PLANTS_00015.JPG" width="320" alt="Synthetic Atta vollenweideri sample 9"></td>
  </tr>
</table>

---

## Citation

If you use WOLO code, datasets, or trained models in your work, please cite:

```bibtex
@article{Plum2024WOLO,
  author    = {Plum, Fabian and Plum, Lena and Bischoff, Corvin and Labonte, David},
  title     = {{WOLO}: Wilson Only Looks Once {\textendash} Estimating ant body mass from reference-free images using deep neural networks},
  journal   = {bioRxiv},
  year      = {2024},
  elocation-id = {2024.05.15.594277},
  doi       = {10.1101/2024.05.15.594277},
  publisher = {Cold Spring Harbor Laboratory},
  url       = {https://www.biorxiv.org/content/10.1101/2024.05.15.594277}
}
```

If you also use the companion 3D models, synthetic pipeline, or tracking integration, please cite:

```bibtex
@article{PlumLabonte2021,
  title   = {scAnt -- An open-source platform for the creation of 3D models of arthropods (and other small objects)},
  author  = {Plum, Fabian and Labonte, David},
  journal = {PeerJ},
  volume  = {9},
  year    = {2021},
  doi     = {10.7717/peerj.11155}
}

@article{Plum2023,
  title   = {replicAnt: a pipeline for generating annotated images of animals in complex environments using Unreal Engine},
  author  = {Plum, Fabian and Bulla, René and Beck, Hendrik K. and Imirzian, Natalie and Labonte, David},
  journal = {Nature Communications},
  volume  = {14},
  year    = {2023},
  doi     = {10.1038/s41467-023-42898-9}
}

@article{Plum2024,
  title     = {OmniTrax: A deep learning-driven multi-animal tracking and pose-estimation add-on for Blender},
  author    = {Plum, Fabian},
  journal   = {Journal of Open Source Software},
  volume    = {9},
  number    = {95},
  pages     = {5549},
  year      = {2024},
  doi       = {10.21105/joss.05549}
}
```

---

## Contributing

Pull requests are warmly welcome. For major changes, please open an issue first to discuss what you would like to change.

## License

Code is released under the **[MIT License](LICENSE)** (© 2026 Fabian Plum, David Labonte). Datasets, 3D photogrammetric models, trained checkpoints, and supplementary tables on Zenodo are released under **[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)**.
