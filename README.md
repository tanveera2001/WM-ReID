# WM-ReID: Video-based Person Re-identification Using a World Model

<p align="center">
  <img src="paper/figs/fig2_arch.png" alt="WM-ReID Main Methodology" width="100%">
</p>

CSE 465 (Section 3), Fall 2026, North South University  
Supervisor: Dr. Nabeel Mohammed

| Name | ID | Email |
|---|---|---|
| Md. Tanveer Ahmed | 2311582042 | tanveer.ahmed07@northsouth.edu |
| Md Fahad Islam Athoy | 2312344642 | fahad.athoy@northsouth.edu |
| Md. Rezwan Ahmed | 2312861042 | rezwan.ahmed1@northsouth.edu |

## What this project does

Video person re-identification usually works well on the cameras a model was trained on and drops a lot on new cameras. WM-ReID uses the encoder of a video world model (**V-JEPA 2, ViT-L**) as the backbone. We train it on **MARS** and test it, without any fine-tuning, on three unseen datasets: **iLIDS-VID**, **PRID-2011** and **DukeMTMC-VideoReID**.

The final method is **WM-ReID 8B+c**. It has the following parts:

- **Backbone and fine-tuning:** a V-JEPA 2 ViT-L encoder. Encoder blocks 17–24 are fine-tuned with layer-wise LR decay of 0.85.
- **Head:** attentive pooling, then a BNNeck head.
- **Losses:** ID cross-entropy plus a soft-margin batch-hard triplet loss.
- **Prediction loss:** an L1 loss on masked tokens with weight λ = 1. Its targets come from a frozen V-JEPA 2.
- **Camera-aware batches:** half of the batches pair 2 same-camera and 2 other-camera tracklets per identity.
- **Test time:**
  - 8 clips per tracklet.
  - **CLN (camera latent normalization) at block 20:** moves each test camera's mean toward the MARS training mean.
  - **CC (camera centering):** subtracts each test camera's mean from the final features.

CLN and CC use test-camera statistics, so they are **transductive**. The results below report inductive and transductive settings separately.

## Main results (rank-1 / mAP, %)

Cross-dataset: trained on MARS, tested on the target dataset. iLIDS-VID and PRID-2011 are averaged over 10 splits.

| Method | Protocol | iLIDS-VID | PRID-2011 | DukeMTMC-VideoReID |
|---|---|---|---|---|
| TF-CLIP (AAAI'24, our run) | inductive | 63.1 / 72.0 | 87.0 / 91.7 | 85.3 / 81.0 |
| TF-CLIP + CC | transductive | 67.8 / 76.5 | 90.7 / 94.0 | 87.2 / 84.5 |
| WM-ReID 4B, 4 clips | inductive | 63.9 / 74.8 | 85.1 / 89.8 | 78.9 / 77.7 |
| WM-ReID 4B, 8 clips | inductive | 64.7 / 74.9 | 85.1 / 89.9 | 78.2 / 77.5 |
| WM-ReID 4B + CLN | transductive | 67.4 / 77.3 | 88.5 / 92.5 | 81.2 / 79.5 |
| WM-ReID 4B + CC | transductive | 75.7 / 83.6 | 90.0 / 93.4 | 87.3 / 87.0 |
| WM-ReID 4B + CC + CLN | transductive | 78.8 / 85.6 | 90.8 / 94.1 | 87.7 / 87.1 |
| WM-ReID 8B+c, 8 clips | inductive | 69.5 / 77.9 | 86.4 / 91.2 | 80.3 / 80.3 |
| WM-ReID 8B+c + CLN | transductive | 72.9 / 80.2 | 90.2 / 93.7 | 83.3 / 82.4 |
| WM-ReID 8B+c + CC | transductive | 78.5 / 85.0 | 92.1 / 94.8 | 88.9 / 88.1 |
| **WM-ReID 8B+c + CC + CLN (final)** | transductive | **79.7 / 85.9** | **92.5 / 95.3** | **89.3 / 88.0** |

In-domain MARS (inductive): WM-ReID 4B 89.1 / 84.3, WM-ReID 8B+c 90.8 / 85.7, TF-CLIP (our run) 92.5 / 89.1.

## Repository layout

```
WM-ReID/
├── notebooks/
│   ├── 1_train/                 training of 8B+c on MARS; prediction-loss ablation
│   ├── 2_cross_dataset_eval/    4B and 8B+c on PRID / iLIDS-VID / Duke with CLN and CC,
│   │                            significance tests, PRID official-split check
│   ├── 3_mars_eval/             in-domain MARS evaluation, centering / re-ranking on MARS
│   ├── 4_baseline_tfclip/       TF-CLIP trained on MARS and tested cross-dataset
│   ├── 5_analysis/              MARS error diagnostics, attention-pooling check
│   ├── 6_extra_mevid/           extra test on MEVID
│   └── 7_paper_figures/         regenerates Fig. 1, 3, 4, 5 of the paper (CPU only)
├── results/                     CSV outputs of the notebooks
│   ├── cross_dataset/  mars/  baseline_tfclip/  analysis/
└── paper/                       LaTeX source (IEEE conference format) and figures
```

Every notebook is saved **with its Kaggle outputs**, so you can read the logs and numbers without running anything.

Naming used in the notebooks:
- **D4-full = 4B**: 4 unfrozen blocks, normal batches.
- **D4-U8C = 8B+c**: 8 unfrozen blocks plus camera-aware batches.
- **L20-offset-glob = CLN**: normalization at block 20 towards the global MARS mean.
- **emb. centering = CC**.

## How to run

All notebooks were run on **Kaggle**: GPU P100 or T4 for training and feature extraction, CPU for the figure and statistics notebooks.

1. Add the datasets to the notebook as Kaggle inputs:
   - MARS
   - iLIDS-VID
   - PRID-2011
   - DukeMTMC-VideoReID
   - MEVID (optional)
2. Turn Internet on. The notebooks clone [V-JEPA 2](https://github.com/facebookresearch/vjepa2) and load its ViT-L weights through `torch.hub`. The TF-CLIP notebook clones [TF-CLIP](https://github.com/AsuradaYuci/TF-CLIP).
3. Run the notebooks in this order:
   1. `1_train/train_wmreid_8Bc_mars.ipynb` writes the checkpoint.
   2. Add that checkpoint as an input to the `2_cross_dataset_eval` and `3_mars_eval` notebooks.
   3. `7_paper_figures` only needs the two feature files `cln_feats_PRID_2011.npz` and `cln_feats_iLIDS_VID.npz` written by `eval_8Bc_prid_ilidsvid.ipynb`. We renamed them with a `u8c_` prefix; the notebook accepts either name.

Model weights (`.pth`), feature files (`.npz`) and the datasets are **not** in this repository because of their size and the dataset licences.

## Requirements

See `requirements.txt`. The Kaggle Python image already has all of these.

## Credits

- V-JEPA 2: Assran et al., Meta FAIR, [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)
- TF-CLIP baseline: Yu et al., AAAI 2024, [AsuradaYuci/TF-CLIP](https://github.com/AsuradaYuci/TF-CLIP)
- MARS evaluation protocol: [liangzheng06/MARS-evaluation](https://github.com/liangzheng06/MARS-evaluation)
- Datasets belong to their owners and are used for research only.
