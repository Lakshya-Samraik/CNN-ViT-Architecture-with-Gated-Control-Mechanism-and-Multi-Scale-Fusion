# CNN-ViT Architecture with Gated Control Mechanism and Multi-Scale Fusion

[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License: MIT](https://shields.io)](LICENSE)

A PyTorch implementation of a hybrid **Convolutional Neural Network + Vision Transformer (CNN-ViT)** pipeline for binary classification of chest X-ray images (**Normal** vs. **Pneumonia**).

This project combines hierarchical spatial feature extraction from a custom 5-block CNN backbone (`ConvNet`) with global self-attention modeling via a 12-layer Vision Transformer (`VisionTransformer`), benchmarking a fixed-learning-rate run against a longer adaptive-learning-rate schedule.

---

## 📌 Project Highlights

- **Hybrid CNN–ViT Architecture (`CNNViTHybrid`)**: Extracts multi-stage local spatial representations through a 5-block convolutional backbone before projecting feature maps into patch tokens for global self-attention.
- **Two-Strategy Training Benchmark**: Compares a fast, fixed-learning-rate baseline (`10 epochs`, `LR = 0.002`) against a longer, adaptive-learning-rate schedule (`20 epochs`, `LR = 0.0015` with `ReduceLROnPlateau`).
- **Automated Evaluation Suite**: Generates **16 diagnostic visualizations** in `Outputs/` covering training curves, confusion matrices, ROC/PR curves, threshold tuning, class distribution, and summary metrics.
- **Unit Tested & Reproducible**: Includes model tests in `tests/test_models.py` and deterministic seed initialization (`seed = 42`) across PyTorch, NumPy, Python `random`, cuDNN, and DataLoader workers.

---

## 🧠 Model Architecture

The `CNNViTHybrid` model processes `64×64` RGB chest X-ray images in two sequential stages:

```text
Input Image [B, 3, 64, 64]
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  1. Custom CNN Backbone (ConvNet)                        │
│     • Block 1: Conv2d(3→64, k=7, s=2) + BN + ReLU + Pool │
│     • Block 2: Conv2d(64→128, k=5)    + BN + ReLU + Pool │
│     • Block 3: Conv2d(128→256, k=3)   + BN + ReLU + Pool │
│     • Block 4: Conv2d(256→512, k=3)   + BN + ReLU + Pool │
│     • Block 5: Conv2d(512→768, k=3)   + BN + ReLU        │
│     Output Feature Map: [B, 768, 2, 2]                   │
└──────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  2. Vision Transformer (VisionTransformer)               │
│     • PatchEmbedding: 1×1 Conv2d → 4 tokens [B, 4, 768]  │
│     • Prepend [CLS] Token + Positional Embeddings        │
│     • 12 × TransformerEncoder Blocks                     │
│       (Heads=12, Embed Dim=768, MLP Ratio=4.0, Drop=0.1) │
│     • LayerNorm → Linear Classifier on [CLS] Token       │
└──────────────────────────────────────────────────────────┘
       │
       ▼
Output Logits [B, 2]  ──►  Normal (0) / Pneumonia (1)
```

---

## ⚙️ Data Pipeline & Training Configuration

### Data Preprocessing & Augmentation
The training directory is split **80% Training / 20% Validation** (`seed=42`), evaluated against a separate held-out **Test** directory:
- **Training Transforms**: Resize (`64×64`), Random Rotation (`±15°`), Random Horizontal Flip (`p=0.5`), Color Jitter (`brightness=0.15`, `contrast=0.15`, `saturation=0.1`), Random Affine (`translate=0.1`, `scale=0.9–1.1`), and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation & Test Transforms**: Deterministic Resize (`64×64`) and ImageNet normalization.

### Experimental Configurations

| Parameter | Short Run (Fixed LR) | Long Run (Scheduled LR) |
| :--- | :--- | :--- |
| **Input Resolution** | `64 × 64` | `64 × 64` |
| **Batch Size** | `128` | `128` |
| **Epochs** | `10` | `20` |
| **Optimizer** | `Adam` | `Adam` |
| **Initial Learning Rate** | `0.002` | `0.0015` |
| **LR Scheduler** | None | `ReduceLROnPlateau` (`factor=0.5`, `patience=3`, `min_lr=1e-6`) |
| **Loss Function** | `CrossEntropyLoss` | `CrossEntropyLoss` |
| **Transformer Depth / Heads** | `12 layers` / `12 heads` | `12 layers` / `12 heads` |
| **Embedding Dimension** | `768` | `768` |
| **Saved Model Checkpoint** | `ai_model_state_dict.pth` | `vit_model_test_state_dict.pth` |

---

## 📊 Visual Results & Evaluation

All training curves and test-set evaluation charts are stored in the `Outputs/` directory.

### 1. Training & Validation Curves

| Short Run (`LR = 0.002`) | Long Run (`LR = 0.0015` + Scheduler) |
| :---: | :---: |
| ![Short Run Accuracy](Outputs/Short_Run_LR_0.002_accuracy.png) | ![Long Run Accuracy](Outputs/Long_Run_LR_0.0015_Scheduled_accuracy.png) |
| ![Short Run Loss](Outputs/Short_Run_LR_0.002_loss.png) | ![Long Run Loss](Outputs/Long_Run_LR_0.0015_Scheduled_loss.png) |

### 2. Confusion Matrices & Summary Metrics

| Short Run Confusion Matrix | Long Run Confusion Matrix |
| :---: | :---: |
| ![Short Confusion Matrix](Outputs/Short_Training_LR_0.002_confusion_matrix.png) | ![Long Confusion Matrix](Outputs/Long_Training_LR_0.0015_Scheduled_confusion_matrix.png) |
| ![Short Summary Metrics](Outputs/Short_Training_LR_0.002_summary_metrics.png) | ![Long Summary Metrics](Outputs/Long_Training_LR_0.0015_Scheduled_summary_metrics.png) |

### 3. ROC, Precision–Recall & Threshold Curves (Long Scheduled Run)

| ROC Curve | Precision–Recall Curve | F1 vs. Threshold |
| :---: | :---: | :---: |
| ![Long ROC](Outputs/Long_Training_LR_0.0015_Scheduled_roc_curve.png) | ![Long PR](Outputs/Long_Training_LR_0.0015_Scheduled_pr_curve.png) | ![Long F1](Outputs/Long_Training_LR_0.0015_Scheduled_f1_threshold.png) |

---

## 📂 Repository Structure

```text
CNN-ViT-Architecture-with-Gated-Control-Mechanism-and-Multi-Scale-Fusion/
├── Outputs/                                                  # Saved training & evaluation visualizations
│   ├── Short_Run_LR_0.002_accuracy.png
│   ├── Short_Run_LR_0.002_loss.png
│   ├── Short_Training_LR_0.002_class_distribution.png
│   ├── Short_Training_LR_0.002_confusion_matrix.png
│   ├── Short_Training_LR_0.002_f1_threshold.png
│   ├── Short_Training_LR_0.002_pr_curve.png
│   ├── Short_Training_LR_0.002_roc_curve.png
│   ├── Short_Training_LR_0.002_summary_metrics.png
│   ├── Long_Run_LR_0.0015_Scheduled_accuracy.png
│   ├── Long_Run_LR_0.0015_Scheduled_loss.png
│   ├── Long_Training_LR_0.0015_Scheduled_class_distribution.png
│   ├── Long_Training_LR_0.0015_Scheduled_confusion_matrix.png
│   ├── Long_Training_LR_0.0015_Scheduled_f1_threshold.png
│   ├── Long_Training_LR_0.0015_Scheduled_pr_curve.png
│   ├── Long_Training_LR_0.0015_Scheduled_roc_curve.png
│   └── Long_Training_LR_0.0015_Scheduled_summary_metrics.png
├── src/
│   └── transfer.py                                           # Hybrid CNN-ViT architecture, training & evaluation pipeline
├── tests/
│   └── test_models.py                                        # Unit tests for model architecture & forward passes
├── .gitignore
├── LICENSE                                                   # MIT License
├── README.md
└── requirements.txt                                          # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com
cd CNN-ViT-Architecture-with-Gated-Control-Mechanism-and-Multi-Scale-Fusion
pip install -r requirements.txt
```

### 2. Configure Dataset Paths
Update the local dataset paths (and optional pretrained CNN weights path) inside `src/transfer.py`:
```python
pytorch_state_dict_path = "path/to/classification.pth"  # Optional pretrained CNN weights
train_path = "path/to/chest_xray/train"
test_path = "path/to/chest_xray/test"
```

### 3. Run Training & Evaluation
```bash
python src/transfer.py
```

### 4. Run Tests
```bash
pytest tests/test_models.py
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
