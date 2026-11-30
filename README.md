# Chest X-Ray Pneumonia Classification using a CNN-ViT Hybrid

A PyTorch implementation of a hybrid **Convolutional Neural Network + Vision Transformer (CNN-ViT)** architecture designed for binary classification of chest X-ray images (**Normal** vs. **Pneumonia**). 

This project combines local spatial feature extraction from a custom 5-block CNN backbone with global self-attention modeling via a 12-layer Vision Transformer, comparing a short fixed-LR training strategy against a longer adaptive-LR schedule.

---

## 🧠 Model Architecture

The `CNNViTHybrid` model processes `64x64` RGB chest X-ray images in two stages:

1. **CNN Feature Extractor (`ConvNet`)**:
   - A 5-block convolutional backbone (`3 -> 64 -> 128 -> 256 -> 512 -> 768` channels) utilizing `BatchNorm2d`, `ReLU`, and `MaxPool2d`.
   - Outputs dense spatial feature maps of shape `[Batch, 768, H, W]`, optionally initialized with pretrained CNN weights (`classification.pth`).
2. **Vision Transformer (`VisionTransformer`)**:
   - **Patch Embedding**: Uses a `1x1` convolution (`PatchEmbedding`) to project the 768-channel CNN feature maps into flattened spatial tokens.
   - **Transformer Encoder**: Prepends a learnable `[CLS]` token and positional embeddings, passing the sequence through **12 Transformer blocks** (`embed_dim=768`, `heads=12`, `mlp_ratio=4.0`, `dropout=0.1`).
   - **Classification Head**: Extracts the normalized `[CLS]` token representation to output logits for the 2 classes.

---

## 📂 Repository Structure

Based on the project directory and generated artifacts:

```text
├── src/                                                      # Training and evaluation source code
└── Outputs/                                                  # Generated training curves & evaluation plots
    ├── Short_Run_LR_0.002_accuracy.png
    ├── Short_Run_LR_0.002_loss.png
    ├── Short_Training_LR_0.002_class_distribution.png
    ├── Short_Training_LR_0.002_confusion_matrix.png
    ├── Short_Training_LR_0.002_f1_threshold.png
    ├── Short_Training_LR_0.002_pr_curve.png
    ├── Short_Training_LR_0.002_roc_curve.png
    ├── Short_Training_LR_0.002_summary_metrics.png
    ├── Long_Run_LR_0.0015_Scheduled_accuracy.png
    ├── Long_Run_LR_0.0015_Scheduled_loss.png
    ├── Long_Training_LR_0.0015_Scheduled_class_distribution.png
    ├── Long_Training_LR_0.0015_Scheduled_confusion_matrix.png
    ├── Long_Training_LR_0.0015_Scheduled_f1_threshold.png
    ├── Long_Training_LR_0.0015_Scheduled_pr_curve.png
    ├── Long_Training_LR_0.0015_Scheduled_roc_curve.png
    └── Long_Training_LR_0.0015_Scheduled_summary_metrics.png
```

---

## ⚙️ Training & Experimental Setup

- **Dataset**: Chest X-Ray Images (`Normal` and `Pneumonia` folders) split **80% Training / 20% Validation** with a dedicated held-out **Test** set (`seed=42`).
- **Data Augmentation (Train)**: Resize (`64x64`), Random Rotation (`±15°`), Random Horizontal Flip (`p=0.5`), Color Jitter, Random Affine transformations, and ImageNet normalization.
- **Loss & Optimizer**: `CrossEntropyLoss` with `Adam` (`batch_size=128`).

### Compared Training Runs
1. **Short Run (Fixed LR)**: `10 epochs` at a constant learning rate of `0.002` (saved as `ai_model_state_dict.pth`).
2. **Long Run (Adaptive LR)**: `20 epochs` starting at `0.0015` paired with a `ReduceLROnPlateau` scheduler (`factor=0.5`, `patience=3`, `min_lr=1e-6`, saved as `vit_model_test_state_dict.pth`).

---

## 📊 Evaluation & Visual Outputs

Both models are automatically evaluated on the test set, generating 8 diagnostic plots per experiment inside `Outputs/`:
- **Training Curves**: Epoch-by-epoch Training vs. Validation Accuracy and Loss.
- **Confusion Matrix**: True vs. Predicted counts for `Normal` and `Pneumonia`.
- **ROC & Precision-Recall Curves**: Full threshold curves with calculated `ROC AUC` and `PR AUC`.
- **F1 vs. Threshold Analysis**: Sweeps probability thresholds from `0.10` to `0.95` to pinpoint the optimal decision boundary.
- **Summary Metrics & Class Distribution**: Bar charts covering Accuracy, Weighted Precision, Recall, F1-Score, ROC AUC, and test set balance.

---

## 🚀 Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn tqdm
```

### Configuration & Execution
1. Update the dataset and pretrained weight paths in `main()` to match your local environment:
   ```python
   pytorch_state_dict_path = "path/to/classification.pth" # Optional pretrained CNN weights
   train_path = "path/to/chest_xray/train"
   test_path = "path/to/chest_xray/test"
   ```
2. Run the training and evaluation pipeline:
   ```bash
   python src/main.py
   ```
