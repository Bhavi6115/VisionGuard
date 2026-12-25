# 🏭 VisionGuard — Manufacturing Defect Detection System

### Automated Industrial Quality Inspection Using Deep Learning & Computer Vision

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![ResNet50](https://img.shields.io/badge/Model-ResNet50-purple)
![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-cyan)
![Status](https://img.shields.io/badge/Status-Completed-success)
![Internship](https://img.shields.io/badge/Internship-CodeAnova-purple)

**VisionGuard** is an end-to-end deep learning system designed to automatically identify manufacturing defects in industrial casting product images.

The system uses **ResNet50 Transfer Learning** to classify product images into two categories: **DEFECTIVE** and **NORMAL**. It incorporates data augmentation, class weighting, two-stage model training, TensorBoard experiment tracking, resumable checkpoints, and standalone image inference.

> Developed as part of the CodeAnova Machine Learning Internship — Task 2.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Objectives](#-project-objectives)
- [Key Results](#-key-results)
- [Technology Stack](#-technology-stack)
- [Dataset and Preprocessing](#-dataset-and-preprocessing)
- [Model Architecture](#-model-architecture)
- [Training Strategy](#-training-strategy)
- [Model Evaluation](#-model-evaluation)
- [Trained Model Weights](#-trained-model-weights)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Train the Model](#-how-to-train-the-model)
- [Resume Training](#-resume-training)
- [Experiment Tracking](#-experiment-tracking)
- [Single-Image Inference](#-single-image-inference)
- [7-Day Development Timeline](#-7-day-development-timeline)
- [Deliverables](#-project-deliverables)
- [Limitations](#-limitations-and-considerations)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🔍 Project Overview

Manufacturing quality control requires reliable inspection to identify defective products before they move further along the production process.

Traditional manual inspection can be time-consuming and may be inconsistent. VisionGuard explores how deep learning and computer vision can support industrial quality inspection through automated image classification.

The system:

1. Accepts an industrial casting product image.
2. Preprocesses and resizes the image.
3. Passes the image through a fine-tuned ResNet50 model.
4. Predicts whether the product is DEFECTIVE or NORMAL.
5. Displays prediction confidence and class probabilities.

**Primary Objective:** Develop a CNN-based classification system that achieves greater than 90% test accuracy while maintaining high recall for defective products.

### Project Highlights

- ResNet50-based transfer learning.
- Two-stage training with gradual unfreezing.
- Custom `DefectRecall` metric.
- Class imbalance handling using class weights.
- Data augmentation for improved generalization.
- TensorBoard experiment tracking.
- Per-epoch model checkpoints.
- Training resume support.
- Standalone CLI inference using `predict.py`.

---

## 🎯 Project Objectives

- Explore and understand an industrial casting product dataset.
- Build a reliable image preprocessing pipeline.
- Implement data augmentation to improve model generalization.
- Handle class imbalance using class weights.
- Apply transfer learning using ResNet50.
- Fine-tune deeper convolutional layers.
- Track defective-class recall during training.
- Evaluate the model using multiple classification metrics.
- Generate confusion matrix and ROC-AUC visualizations.
- Implement resumable model checkpoints.
- Build a standalone inference script for single-image classification.

---

## 🏆 Key Results

VisionGuard achieved **96.50% test accuracy** on a separate test dataset containing 715 industrial casting images.

The model exceeded its primary accuracy, defect recall, and ROC-AUC targets.

### Performance Summary

| Metric | Target | Achieved | Status |
|---|---:|---:|---|
| Test Accuracy | >90% | **96.50%** | ✅ Passed |
| Defect Recall (Class 0) | >85% | **94.70%** | ✅ Passed |
| ROC-AUC (Defect Class) | >0.92 | **0.9928** | ✅ Passed |
| Defect Precision | — | **99.77%** | High |
| Defect F1-Score | — | **97.17%** | High |
| Normal Precision | — | **91.58%** | — |
| Normal Recall | — | **99.62%** | — |
| Normal F1-Score | — | **95.43%** | — |

### Additional Training Results

| Parameter | Result |
|---|---|
| Fine-Tuned Validation Accuracy | **99.57%** |
| Test Dataset Size | 715 images |
| Training Time | Approximately 13 minutes per epoch on local CPU |
| Fine-Tuning | Early stopping at Stage 2, epoch 5 |
| Best Weights | Restored automatically |

The model demonstrates strong classification performance, particularly in identifying defective casting products.

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning Framework | TensorFlow 2.x / Keras |
| Model Architecture | ResNet50 |
| Transfer Learning | ImageNet Pretrained Weights |
| Image Processing | Pillow, OpenCV |
| Numerical Processing | NumPy |
| Data Pipeline | TensorFlow `tf.data` |
| Data Augmentation | Keras Preprocessing Layers |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Experiment Tracking | TensorBoard |
| Version Control | Git, GitHub |

---

## 📦 Dataset and Preprocessing

**Dataset:** [Real-Life Industrial Dataset of Casting Product — Kaggle](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)

The project uses industrial casting product images to identify defective and normal products.

### Classification Classes

| Dataset Folder | Class Label | Meaning |
|---|---:|---|
| `def_front` | 0 | DEFECTIVE |
| `ok_front` | 1 | NORMAL |

### Dataset Distribution

| Dataset Split | Total Images |
|---|---:|
| Original Training Dataset | 6,256 |
| Training Split (85%) | 5,318 |
| Validation Split (15%) | 938 |
| Official Test Dataset | 715 |

### Training Dataset Class Distribution

| Class | Images |
|---|---:|
| DEFECTIVE | 3,381 |
| NORMAL | 2,875 |

### Official Test Dataset Distribution

| Class | Images |
|---|---:|
| DEFECTIVE | 453 |
| NORMAL | 262 |
| **Total** | **715** |

### Image Preprocessing

The preprocessing pipeline includes:

- Image loading using TensorFlow/Keras.
- Resizing to `224 × 224` pixels.
- RGB image processing.
- Pixel normalization using `1./255`.
- Batch size of 32.
- Dataset caching using `cache()`.
- Prefetching for efficient data loading.

### Data Augmentation

The following augmentation techniques are applied to training images only:

| Technique | Configuration |
|---|---|
| Horizontal Flip | Random |
| Rotation | 8% |
| Zoom | 10% |
| Contrast | 10% |

These transformations help the model learn variations in product appearance and reduce over-reliance on specific image patterns.

### Class Imbalance Handling

Class weights are calculated and supplied during model training.

| Class | Label | Class Weight |
|---|---:|---:|
| DEFECTIVE | 0 | 1.06 |
| NORMAL | 1 | 1.09 |

The weighting scheme gives additional importance to the defective class to support defect recall.

---

## 🧠 Model Architecture

### ResNet50 Transfer Learning

The primary classification model uses ResNet50 with ImageNet-pretrained weights.

**Base configuration:**

```python
ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
```

### Custom Classification Head

The pretrained ResNet50 backbone is combined with a custom classification head:

1. `GlobalAveragePooling2D()`
2. `Dropout(0.5)`
3. `Dense(1, activation="sigmoid")`

The sigmoid output produces a probability for binary classification.

### Model Parameters

| Parameter | Count |
|---|---:|
| Total Parameters | 23,589,761 |
| Trainable Parameters — Stage 1 | 2,049 |
| Non-Trainable Parameters — Frozen Base | 23,587,712 |

### Custom DefectRecall Metric

A custom metric named `DefectRecall` was implemented to track recall for class `0`, representing DEFECTIVE products.

This allows the training process to monitor how effectively the model identifies defective products rather than focusing only on overall accuracy.

**Implementation:** `src/model.py`

---

## ⚙️ Training Strategy

VisionGuard uses a two-stage transfer learning approach.

### Stage 1 — Frozen Base Training

The ResNet50 backbone is frozen while the custom classification head is trained.

**Configuration:**

- Architecture: ResNet50
- Pretrained weights: ImageNet
- Epochs: 10
- Optimizer: Adam
- Learning rate: `0.001`
- Loss: Binary Cross-Entropy
- Custom metric: DefectRecall
- Callbacks:
  - ReduceLROnPlateau
  - EarlyStopping
  - ModelCheckpoint
  - TensorBoard

### Stage 2 — Fine-Tuning

Selected deeper ResNet50 layers are unfrozen to adapt pretrained image features to industrial casting images.

**Configuration:**

- Fine-tuning: Last two ResNet blocks.
- Unfreezing starts from: `conv4_block1_1_conv`
- Optimizer: Adam
- Learning rate: `0.00001`
- Maximum epochs: 5
- Best model weights restored automatically.

Fine-tuning allows the pretrained network to learn more task-specific visual features.

### Training Outcome

| Training Stage | Result |
|---|---:|
| Stage 1 | Frozen-base training completed |
| Stage 2 | Fine-tuning with early stopping |
| Final Validation Accuracy | **99.57%** |

---

## 📊 Model Evaluation

The final model was evaluated using the official test dataset containing 715 images.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- ROC-AUC

### Confusion Matrix

| Actual / Predicted | DEFECTIVE | NORMAL |
|---|---:|---:|
| **DEFECTIVE** | **429 (TP)** | 24 (FN) |
| **NORMAL** | 1 (FP) | **261 (TN)** |

### Evaluation Insights

**1. Defective Product Detection**

The model correctly identified 429 out of 453 defective products.

Defect recall:

\[
\frac{429}{429+24}\times100 = 94.70\%
\]

**2. Defect Precision**

Only one normal product was incorrectly classified as defective.

\[
\frac{429}{429+1}\times100 = 99.77\%
\]

**3. Normal Product Recognition**

The model correctly identified 261 out of 262 normal products, achieving 99.62% normal recall.

**4. ROC-AUC**

The model achieved a defect-class ROC-AUC of **0.9928**, indicating strong class-discrimination performance on the test dataset.

### Generated Evaluation Reports

The evaluation pipeline generates:

- `reports/evaluation_report.txt`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`

---

## 📦 Trained Model Weights

Due to GitHub's file-size limits, trained model weights are hosted externally on Google Drive.

**Google Drive Folder:** [Download VisionGuard Model Weights](https://drive.google.com/drive/folders/1lR0uc_-_GTZq3n2IRZboG4DIwKW--OVQ?usp=sharing)

### Available Models

| Model File | Size | Description |
|---|---:|---|
| `visionguard_final.h5` | 90.4 MB | H5 model export |
| `visionguard_final.keras` | 259.2 MB | Native Keras 3 model used by project scripts |

### Local Model Paths

```text
models/visionguard_final.keras
models/visionguard_final.h5
```

Download the required model file and place it inside the project's `models/` directory.

Make sure the filename matches the one expected by the training or inference script.

**Note:** The `.keras` file is the native Keras 3 model used by the project scripts. The `.h5` file is also provided as an alternative exported model.

---

## 📁 Project Structure

```text
visionguard/
│
├── .gitignore
├── README.md
├── requirements.txt
├── PERFORMANCE_REPORT.MD
│
├── data/
│   └── casting_data/              # Dataset (git-ignored)
│       ├── train/
│       │   ├── def_front/
│       │   └── ok_front/
│       └── test/
│           ├── def_front/
│           └── ok_front/
│
├── logs/                          # TensorBoard logs (git-ignored)
│
├── models/
│   ├── .gitkeep
│   ├── best_model.keras
│   ├── checkpoint_epoch_01.keras
│   ├── ...
│   ├── checkpoint_epoch_15.keras
│   ├── visionguard_final.keras
│   └── visionguard_final.h5
│
├── notebooks/
│   └── 01_explore.ipynb
│
├── reports/
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── model_summary.txt
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── evaluation_report.txt
│
└── src/
    ├── __init__.py
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    ├── plot_final_curves.py
    └── predict.py
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip
- VS Code or another Python IDE
- Sufficient RAM and storage for deep learning workloads

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd visionguard
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv venv
```

### 3. Activate the Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download the Dataset

Download the [Kaggle Casting Product Dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product).

Extract the dataset into:

```text
data/casting_data/
```

Verify that the following directories exist:

```text
data/casting_data/train/def_front
data/casting_data/train/ok_front
data/casting_data/test/def_front
data/casting_data/test/ok_front
```

### 6. Download Trained Model Weights

Download the required model from the Google Drive folder listed in the **Trained Model Weights** section.

Place the model inside:

```text
models/
```

---

## 🚀 How to Train the Model

Run the training script from the repository root:

```powershell
python src/train.py
```

The training pipeline performs:

1. Dataset loading and preprocessing.
2. Data augmentation.
3. Class weight calculation.
4. Frozen-base ResNet50 training.
5. Fine-tuning of deeper convolutional layers.
6. TensorBoard logging.
7. Per-epoch checkpoint saving.
8. Best-model restoration.

---

## 🔄 Resume Training

VisionGuard supports training recovery through saved epoch checkpoints.

When training is interrupted, resume from the latest available checkpoint using:

```powershell
python src/train.py --resume
```

This avoids restarting training from the beginning.

### Checkpoint Support

Each completed epoch saves a checkpoint in:

```text
models/checkpoint_epoch_XX.keras
```

The project also maintains:

- `models/best_model.keras`
- `models/visionguard_final.keras`
- `models/visionguard_final.h5`

---

## 📈 Experiment Tracking

TensorBoard is used to monitor model training and visualize experiment metrics.

Launch TensorBoard using:

```powershell
tensorboard --logdir=logs
```

Open the displayed local TensorBoard URL in your browser.

TensorBoard helps visualize training progress, validation metrics, and learning behavior across epochs.

---

## 🔬 Evaluate the Model

Run the evaluation script:

```powershell
python src/evaluate.py
```

The evaluation script calculates test performance and generates the following reports:

```text
reports/
├── evaluation_report.txt
├── confusion_matrix.png
└── roc_curve.png
```

These outputs provide a detailed view of model performance, classification errors, and class discrimination.

---

## 🖼️ Single-Image Inference

VisionGuard includes a standalone CLI inference script named `predict.py`.

It allows users to classify an individual casting product image without needing the complete training dataset.

### Run Prediction

```powershell
python src/predict.py --image "data/casting_data/test/def_front/cast_def_0_7.jpeg"
```

### Example Output

```text
=======================================================
 VisionGuard — Single-Image Inference
=======================================================

Image       : data/casting_data/test/def_front/cast_def_0_7.jpeg
Model       : models/visionguard_final.keras

Prediction  : DEFECTIVE
Confidence  : 99.89%

Defective P : 0.9989
Normal P    : 0.0011

=======================================================
```

The output includes:

- Input image path.
- Loaded model.
- Predicted classification.
- Prediction confidence.
- Defective probability.
- Normal probability.

This makes it possible to test individual product images directly through the command line.

---

## 🗓️ 7-Day Development Timeline

| Day | Work Completed |
|---|---|
| Day 1 | Dataset download, folder structure, class audit and visualization |
| Day 2 | Data pipeline, 85/15 split, augmentation, normalization and class weights |
| Day 3 | ResNet50 architecture and custom DefectRecall metric |
| Day 4–5 | Two-stage training, TensorBoard, checkpoints and resume support |
| Day 6 | Model evaluation, confusion matrix and ROC-AUC analysis |
| Day 7 | CLI inference, training curves, performance report and documentation |

---

## ✅ Project Deliverables

- [x] Complete training source code.
- [x] ResNet50 transfer learning implementation.
- [x] Custom DefectRecall metric.
- [x] Two-stage training and fine-tuning.
- [x] Data preprocessing and augmentation.
- [x] Class imbalance handling.
- [x] Saved model weights in `.h5` and `.keras` formats.
- [x] TensorBoard experiment tracking.
- [x] Per-epoch checkpoint saving.
- [x] Training resume functionality.
- [x] Single-image CLI inference using `predict.py`.
- [x] Test evaluation and classification report.
- [x] Confusion matrix visualization.
- [x] ROC-AUC curve.
- [x] Training curves.
- [x] Performance report and README documentation.

---

## ⚠️ Limitations and Considerations

VisionGuard is an educational computer vision project developed using a specific industrial casting dataset.

### 1. Dataset Generalization

The dataset contains casting product images captured under controlled conditions. Performance on other manufacturing lines, products, or imaging environments has not been established.

### 2. Lighting and Background Variations

Changes in lighting, camera angle, image quality, and background conditions may affect prediction performance.

### 3. Real-World Manufacturing Validation

The model requires further testing on real production-line images before being considered for industrial deployment.

### 4. Automated Inspection Limitations

The model provides image-based classification and should be treated as an inspection-support tool rather than a complete replacement for industrial quality assurance procedures.

### 5. Class-Specific Evaluation

Defect recall, defect precision, false negatives, and false positives should all be considered when evaluating the model. Overall accuracy alone is insufficient for assessing manufacturing inspection quality.

---

## 🔮 Future Improvements

Potential enhancements include:

- Evaluate the model on additional manufacturing datasets.
- Test performance under different lighting conditions.
- Explore real-time camera-based defect detection.
- Extend classification to multiple defect categories.
- Integrate Grad-CAM for visual explanations.
- Develop a web-based inspection dashboard.
- Add batch image prediction and reporting.
- Explore object detection and defect localization.
- Investigate deployment on edge devices.

---

## 👩‍💻 Author

**Bhavika S. Vasule**

Computer Engineering Student

**Internship:** CodeAnova — Machine Learning Internship

**Task:** Machine Learning Task 2

**Project:** VisionGuard — Manufacturing Defect Detection System

**GitHub:** [Bhavi6115](https://github.com/Bhavi6115/VisionGuard)

**Demo Link:** Drive link: (https://drive.google.com/file/d/1DrTNt5GAlUbL6WNFznJRSn1JaMfj28uA/view?usp=sharing)
---

### ⭐ Acknowledgements

Special thanks to **CodeAnova** for providing the opportunity to work on this Machine Learning Internship project.

This project provided hands-on experience in computer vision, transfer learning, CNN architectures, model evaluation, experiment tracking, checkpoint management, and image-based inference.

---

<p align="center">

**VisionGuard — Bringing Deep Learning to Industrial Quality Inspection.** 🏭

*Built with Python, TensorFlow and ResNet50.*

</p>