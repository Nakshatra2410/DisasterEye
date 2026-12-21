# Phase 3 Preprocessing Report — DisasterEye

## 1. Split Summary & Leakage Prevention

All splits are created at the **parent $1024 \times 1024$ image-pair level** before $512 \times 512$ tiling, ensuring zero spatial overlap or patch leakage across `train`, `validation`, and `test`:

- `train/` + `validation/`: Derived from the official xBD `train` split (`2,799` pairs) using a deterministic (`seed=42`) **event-stratified 85% / 15% split** across all 10 disaster events.
- `test/`: Derived exclusively from the official xBD `test` split (`933` pairs) and held completely untouched during training and weight calculation.

| Split | Parent Pairs ($1024 \times 1024$) | Total Tiles ($512 \times 512$) | Tiles w/ Classified Buildings | Tiles w/ Damage | Empty Tiles |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 2,379 | 9,516 | 5,816 | 3,316 | 3,700 |
| **Validation** | 420 | 1,680 | 1,033 | 579 | 647 |
| **Test** | 933 | 3,732 | 2,207 | 1,185 | 1,525 |
| **Total** | **3,732** | **14,928** | **9,056** | **5,080** | **5,872** |

Zero parent pair overlap (`train ∩ validation = ∅`, `train ∩ test = ∅`, `validation ∩ test = ∅`) and `0` invalid WKT polygons were observed across all splits.

---

## 2. Class Distribution & Imbalance Analysis

### Polygon Counts
| Class | Train Polygons | Validation Polygons | Test Polygons |
| :--- | :---: | :---: | :---: |
| `no-damage` (1) | 102,792 | 14,634 | 41,427 |
| `minor-damage` (2) | 12,728 | 2,252 | 4,798 |
| `major-damage` (3) | 11,856 | 2,305 | 3,850 |
| `destroyed` (4) | 11,716 | 1,511 | 3,775 |
| `un-classified` (`255` ignore) | 2,572 | 421 | 1,012 |

### Pixel-Level Distribution (on $512 \times 512$ Tiles)
| Class ID & Name | Train Pixels (% valid) | Validation Pixels (% valid) | Test Pixels (% valid) |
| :--- | :---: | :---: | :---: |
| `0` Background | 2,343,006,143 (93.9701%) | 416,589,608 (94.6700%) | 920,384,155 (94.1462%) |
| `1` No damage | 112,111,550 (4.4964%) | 16,124,266 (3.6642%) | 43,877,456 (4.4882%) |
| `2` Minor damage | 13,007,136 (0.5217%) | 2,928,467 (0.6655%) | 4,748,603 (0.4857%) |
| `3` Major damage | 16,993,538 (0.6816%) | 3,128,020 (0.7108%) | 5,531,286 (0.5658%) |
| `4` Destroyed | 8,233,725 (0.3302%) | 1,273,660 (0.2894%) | 3,070,503 (0.3141%) |
| `255` Un-classified | 1,210,212 (0.0485% of all) | 357,899 (0.0813% of all) | 709,405 (0.0725% of all) |

### Mitigation Strategy
Because background pixels (~94%) heavily outnumber damaged building classes (~0.33%–0.68% each):
1. **Smoothed inverse-frequency class weights** computed strictly from `train` pixels (`power=0.5`, clipped to `[1.0, 25.0]`):  
   `[1.0, 4.5715, 13.4213, 11.7421, 16.869]` for classes `[0, 1, 2, 3, 4]`.
2. **Damage-aware `WeightedRandomSampler`** (`build_damage_aware_sampler`) oversampling tiles with damage (`4.0x`) and intact buildings (`1.5x`) relative to empty background tiles (`0.25x`).
3. **`ignore_index=255`** so `un-classified` roofs are excluded from loss and metrics rather than mislabeled as background.

---

## 3. Empirical Technical Audit Findings

| Technical Factor | Measured Observation | Preprocessing / Modeling Decision |
| :--- | :--- | :--- |
| **Image Registration** | `0` nonzero geotransform origin shifts across all `3,732` pre/post pairs (`2,379` train, `420` val, `933` test). | Pre and post images are pixel-aligned; paired geometric transforms apply identically to `(pre, post, mask)`. |
| **Resolution (GSD)** | Ranges from `1.2525` to `3.1467` (mean `2.2928` train, `2.2982` val, `2.3248` test). | Tile $1024 \times 1024 \rightarrow 4 \times 512 \times 512$ patches instead of downsampling, preserving small roof footprints. |
| **Illumination Shifts** | Mean absolute RGB difference between pre & post averages `7.37` (train), `6.83` (val), `7.38` (test). | Apply ImageNet channel normalization + mild `RandomBrightnessContrast(0.12)` during training. |
| **Swath Nodata Borders** | `442` train, `88` val, and `170` test pairs contain `>1%` pure-black `(0,0,0)` nodata border pixels. | Track `nodata_fraction` in CSV manifests for error analysis and future nodata-aware masking. |

---

## 4. Sample Visualizations

- Tile checks: `documentation/preprocessing_visualizations/guatemala-volcano_00000001_r1_c0_tile.png`, `hurricane-florence_00000001_r1_c1_tile.png`, `hurricane-harvey_00000000_r0_c0_tile.png`, `hurricane-matthew_00000001_r0_c0_tile.png`.
- Paired augmentation alignment verification: `documentation/preprocessing_visualizations/paired_augmentation_alignment.png`.
