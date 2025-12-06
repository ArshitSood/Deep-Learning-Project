import torch
import timm
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"D:\College\SEM7\Deep Learning\butterfly-vit\data"
MODEL_PATH = r"D:\College\SEM7\Deep Learning\butterfly-vit\results\best_vit_model.pth"
OUTPUT_PATH = r"D:\College\SEM7\Deep Learning\butterfly-vit\results\confusion_matrix.png"

IMG_SIZE = 224

eval_tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.1)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225))
])

dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=eval_tfms)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load model
model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=100)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(22, 22))
sns.heatmap(cm_norm, cmap="Blues", xticklabels=False, yticklabels=False)
plt.title("Confusion Matrix (100 Classes)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300)
plt.close()

print("Confusion matrix saved to:", OUTPUT_PATH)
