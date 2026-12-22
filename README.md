# 🏭 VisionGuard — Manufacturing Defect Detection System

**CodeAnova Internship — Machine Learning Task 2**  
**Domain:** Deep Learning / Computer Vision  
**Objective:** Train a deep learning CNN to automatically classify product images from a manufacturing line as **DEFECTIVE** or **NORMAL**, demonstrating applied computer vision for industrial quality control automation.

---

## 🎯 Targets & Requirements

| Metric / Requirement | Target |
|---|---|
| Test Accuracy | **> 90%** |
| Defect Class Recall | **> 85%** |
| ROC-AUC | **> 92% (0.92)** |
| Training Time | < 2 hours on CPU / free GPU |
| Inference | Single-image CLI script (`predict.py`) |
| Checkpoints | Resumable checkpoints saved |

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Framework | TensorFlow 2.x / Keras |
| Architecture | ResNet50 (ImageNet Transfer Learning) |
| Image Processing | Pillow, OpenCV, Matplotlib |
| Data Pipeline | `tf.data`, Keras `image_dataset_from_directory` |
| Augmentation | RandomFlip, RandomRotation, RandomZoom, RandomContrast |
| Evaluation | Scikit-learn, Seaborn, Matplotlib |
| Experiment Tracking | TensorBoard |
| Version Control | Git / GitHub |

---

## 📂 Dataset

- **Dataset:** [Real-Life Industrial Dataset of Casting Product (Kaggle)](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
- **Classes:**
  - `def_front` → **DEFECTIVE (Label `0`)**
  - `ok_front` → **NORMAL (Label `1`)**
- **Directory:** `data/casting_data/`
- **Class Audit & Splits:**

| Split | Defective (`def_front`) | Normal (`ok_front`) | Total |
|---|---:|---:|---:|
| Raw Train | 3,381 | 2,875 | 6,256 |
| Train (85%) | — | — | **5,318** |
| Validation (15%) | — | — | **938** |
| Official Test | — | — | **715** |

- **Preprocessing:** Resize `224 × 224`, Normalize `1./255`, Batch Size `32`, `tf.data` caching + prefetching.
- **Augmentation (Train Only):** Horizontal Flip, Rotation 8%, Zoom 10%, Contrast 10%.
- **Class Imbalance Strategy:** Computed class weights (`DEFECTIVE: 1.06`, `NORMAL: 1.09`) with an extra boost on the Defective class to help meet the **>85% Defect Recall** target.

---

## 🧠 Model Architecture

- **Base Model:** ResNet50 (`weights="imagenet"`, `include_top=False`)
- **Custom Classifier Head:**
  - `GlobalAveragePooling2D()`
  - `Dropout(0.5)`
  - `Dense(1, activation="sigmoid")`
- **Model Summary:**
  - Total Params: `23,589,761` (~90 MB)
  - Trainable Params (Stage 1): `2,049`
  - Non-trainable Params (Frozen Base): `23,587,712`
- **Custom Metric:** `DefectRecall` — tracks recall specifically on class `0` (DEFECTIVE) during training.
- **Fine-Tuning Strategy:** Stage 1 trains frozen base head; Stage 2 unfreezes last 2 blocks (`conv4_block1_1_conv` onward) with Adam `lr=1e-5`.

---

## 🗂️ Project Structure

```text
visionguard/
├── .gitignore
├── README.md
├── requirements.txt
├── PERFORMANCE_REPORT.md
├── data/
│   └── casting_data/
│       ├── train/
│       │   ├── def_front/
│       │   └── ok_front/
│       └── test/
│           ├── def_front/
│           └── ok_front/
├── logs/                        # TensorBoard logs (git-ignored)
├── models/
│   ├── .gitkeep
│   ├── best_model.keras
│   ├── checkpoint_epoch_*.keras
│   └── visionguard_final.keras
├── notebooks/
│   └── 01_explore.ipynb
├── reports/
│   ├── .gitkeep
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── model_summary.txt
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── evaluation_report.txt
└── src/
    ├── __init__.py
    ├── dataset.py               # Data pipeline, augmentation, class weights
    ├── model.py                 # ResNet50 architecture + DefectRecall metric
    ├── train.py                 # Two-stage training, TensorBoard, resume checkpoints
    ├── evaluate.py              # Confusion matrix, ROC-AUC, F1 per class
    └── predict.py               # Single-image CLI inference