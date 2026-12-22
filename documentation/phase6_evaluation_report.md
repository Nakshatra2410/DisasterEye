# Phase 6 Model Evaluation & Comparison Report — DisasterEye

> [!WARNING]
> **PRELIMINARY VERIFICATION RUN:** One or both checkpoints are tagged `is_smoke_test=true` and/or evaluated on a partial subset (`20/3732` tiles). Do **not** cite these preliminary numbers as final research conclusions—re-run without `--max-batches` once full 25-epoch GPU checkpoints (`best_unet.pth` and `best_siamese_unet.pth`) are placed in `model_checkpoints/`.

## 1. Overall Held-Out Test Comparison

- **Test Manifest:** `20` / `3732` tiles evaluated on `cpu` at `256`px.

| Metric | Baseline U-Net (Single-Image) | Siamese U-Net (Pre+Post) | Delta (Siamese − U-Net) |
| :--- | :---: | :---: | :---: |
| Epochs Trained | 2 | 2 | — |
| Mean IoU (All 5 Classes) | 0.2345 | 0.2479 | +0.0134 |
| **Foreground Mean IoU (1–4)** | **0.0127** | **0.0000** | **-0.0127** |
| Macro F1 (All 5 Classes) | 0.2552 | 0.2489 | -0.0063 |
| **Foreground Macro F1 (1–4)** | **0.0245** | **0.0000** | **-0.0245** |
| Overall Pixel Accuracy | 0.8998 | 0.9915 | +0.0917 |
| Inference Latency (ms / tile) | 131.20 ms | 206.98 ms | +75.78 ms |
| Throughput (tiles / sec) | 7.62 | 4.83 | -2.79 |

## 2. Per-Class Performance Breakdown

| Class | U-Net IoU | Siamese IoU | U-Net Precision | Siamese Precision | U-Net Recall | Siamese Recall | U-Net F1 | Siamese F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `background` | 0.8997 | 0.9915 | 0.9953 | 0.9915 | 0.9035 | 1.0000 | 0.9472 | 0.9957 |
| `no-damage` | 0.0381 | 0.0000 | 0.0395 | 0.0000 | 0.5266 | 0.0000 | 0.0735 | 0.0000 |
| `minor-damage` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `major-damage` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `destroyed` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 3. Generated Artifacts

- Per-Class IoU Chart: `c:\Users\priya\Downloads\DisasterEye\documentation\evaluation_charts\per_class_iou_comparison.png`
- Per-Class F1 Chart: `c:\Users\priya\Downloads\DisasterEye\documentation\evaluation_charts\per_class_f1_comparison.png`
- Confusion Matrices: `c:\Users\priya\Downloads\DisasterEye\documentation\evaluation_charts\confusion_matrices.png`
- Training Curves: `c:\Users\priya\Downloads\DisasterEye\documentation\evaluation_charts\training_curves_comparison.png`
- Best Example Predictions: `['c:\\Users\\priya\\Downloads\\DisasterEye\\documentation\\evaluation_charts\\example_predictions_best_0.png', 'c:\\Users\\priya\\Downloads\\DisasterEye\\documentation\\evaluation_charts\\example_predictions_best_1.png']`
- Worst / Error Examples: `['c:\\Users\\priya\\Downloads\\DisasterEye\\documentation\\evaluation_charts\\example_predictions_worst_0.png', 'c:\\Users\\priya\\Downloads\\DisasterEye\\documentation\\evaluation_charts\\example_predictions_worst_1.png']`
