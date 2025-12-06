# Butterfly & Moth Classification Using Vision Transformer (ViT-Base)

Fine-grained image classification across **100 butterfly and moth species** using a **Vision Transformer (ViT-B/16)**.

---

## Final Results

| Metric | Score |
|--------|--------|
| **Best Validation Accuracy** | **95.6%** |
| **Test Accuracy**            | **95.6%** |
| **Model**                    | ViT-Base Patch16-224 |
| **Classes**                  | 100 |

---

## Dataset

This project uses the **Butterfly & Moths Image Classification (100 Species)** dataset from Kaggle:  
🔗 https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species

Download and place it as:
butterfly-vit/
data/
train/
valid/
test/


---

## Repository Structure
```text
butterfly-vit/
│
├─ src/
│ ├─ train_vit.py
│ ├─ inference.py
│ ├─ plot_metrics.py
│ ├─ confusion_matrix.py
│
├─ results/
│ ├─ best_vit_model.pth
│ ├─ accuracy_curve.png
│ ├─ loss_curve.png
│ ├─ confusion_matrix.png
│ ├─ training_history.json
│ ├─ metrics.json
│
├─ requirements.txt
├─ README.md
└─ .gitignore
```

---

## 🛠 Installation

```bash
pip install -r requirements.txt
```

Training the Model
```bash
python src/train_vit.py
```
Best model saved as:
```bash
results/best_vit_model.pth
```

Plot Accuracy & Loss Curves
```bash
python src/plot_metrics.py
```
Outputs:
results/accuracy_curve.png
results/loss_curve.png

Generate Confusion Matrix
```bash
python src/confusion_matrix.py
```
Output:
results/confusion_matrix.png

Inference (Predict Species)
```bash
python src/inference.py "path/to/image.jpg"
```
Example output:
BLUE MORPHO → 92.31%
MALACHITE → 3.82%
CLEOPATRA → 2.61%

Model Architecture
Backbone: Vision Transformer ViT-Base (Patch16-224)
Input: 224 × 224 RGB
Pretraining: ImageNet-1K
Training: Full fine-tuning
Optimizer: AdamW
Scheduler: Cosine Annealing LR
Regularization: Label smoothing, strong augmentations
Parameters: ~86M

Why ViT?
Better global feature capture (important for wing patterns)
Outperforms CNNs on fine-grained classification
Modern architecture widely used in 2024–2025 research
