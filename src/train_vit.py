import os
import time
import json
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = r"D:\College\SEM7\Deep Learning\butterfly-vit\data" # change if needed
BATCH_SIZE = 32
NUM_EPOCHS = 25
NUM_CLASSES = 100
IMG_SIZE = 224
LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
OUTPUT_DIR = "../results"


def get_dataloaders(data_root: str) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "valid")
    test_dir = os.path.join(data_root, "test")

    # Strong-ish augmentation for train, light for val/test
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.1)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_tfms)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_tfms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train size: {len(train_dataset)}, "
          f"Val size: {len(val_dataset)}, "
          f"Test size: {len(test_dataset)}")
    return train_loader, val_loader, test_loader


def create_model(num_classes: int) -> nn.Module:
    # You can switch to convnext_tiny, efficientnetv2_s, etc.
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        num_classes=num_classes
    )
    return model


def accuracy_from_logits(logits, targets):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct, total


def evaluate(model, loader, criterion) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            c, t = accuracy_from_logits(outputs, labels)
            correct += c
            total += t

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(DATA_ROOT)
    model = create_model(NUM_CLASSES).to(DEVICE)

    # Label smoothing CE is in newer PyTorch, otherwise implement manually
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [],
               "train_acc": [], "val_acc": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)
            c, t = accuracy_from_logits(outputs, labels)
            correct += c
            total += t

        scheduler.step()

        train_loss = epoch_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start_time
        print(f"Epoch [{epoch}/{NUM_EPOCHS}] "
              f"Time: {elapsed:.1f}s "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save best model on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),
                       os.path.join(OUTPUT_DIR, "best_vit_model.pth"))
            print(f">>> New best val acc: {best_val_acc:.4f}, model saved.")

    # Load best model and evaluate on test set
    model.load_state_dict(
        torch.load(os.path.join(OUTPUT_DIR, "best_vit_model.pth"),
                   map_location=DEVICE)
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"Final Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

    metrics = {
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    train()
