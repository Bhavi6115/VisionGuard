# VisionGuard — Performance Report

## 1. Dataset Summary
- **Dataset:** Kaggle Real-Life Industrial Dataset of Casting Product
- **Classes:** `def_front` (DEFECTIVE = 0), `ok_front` (NORMAL = 1)
- **Train/Val Split:** 5,318 train / 938 validation (85/15 of 6,256 train images)
- **Official Test Set:** 715 images (453 DEFECTIVE, 262 NORMAL)

## 2. Model Architecture
- **Backbone:** ResNet50 (ImageNet pretrained, frozen base in Stage 1)
- **Head:** GlobalAveragePooling2D → Dropout(0.5) → Dense(1, sigmoid)
- **Training:** Stage 1 frozen base + Stage 2 fine-tuning last 2 blocks (`conv4` onward, lr=1e-5)
- **Tracking:** TensorBoard logs in `logs/`, resumable checkpoints (`checkpoint_epoch_*.keras`)

## 3. Test Set Results (715 images)
| Metric | Value | Target |
|---|---:|---:|
| Accuracy | **96.50%** | > 90% ✅ |
| Defect (Class 0) Recall | **94.70%** | > 85% ✅ |
| Defect Precision | **99.77%** | — |
| Defect F1-Score | **97.17%** | — |
| Normal Precision | 91.58% | — |
| Normal Recall | 99.62% | — |
| ROC-AUC (Defective) | **0.9928** | > 0.92 ✅ |

## 4. Confusion Matrix (Test Set)
| | Predicted Defective | Predicted Normal |
|---|---:|---:|
| Actual Defective | **429** | 24 |
| Actual Normal | 1 | **261** |

## 5. Artifacts
- Training curves: `reports/training_curves.png`
- Confusion matrix: `reports/confusion_matrix.png`
- ROC curve: `reports/roc_curve.png`
- Full text report: `reports/evaluation_report.txt`
- TensorBoard logs: `logs/`

## 6. Inference
```bash
python src/predict.py --image path/to/product.jpg