import json
import matplotlib.pyplot as plt

with open(r"D:\College\SEM7\Deep Learning\butterfly-vit\results\training_history.json") as f:
    h = json.load(f)

epochs = range(1, len(h["train_loss"]) + 1)

# Loss curve
plt.figure(figsize=(10,5))
plt.plot(epochs, h["train_loss"], label="Train Loss")
plt.plot(epochs, h["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss Curve")
plt.legend()
plt.grid(True)
plt.savefig(r"D:\College\SEM7\Deep Learning\butterfly-vit\results\loss_curve.png", dpi=300)
plt.close()

# Accuracy curve
plt.figure(figsize=(10,5))
plt.plot(epochs, h["train_acc"], label="Train Accuracy")
plt.plot(epochs, h["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training & Validation Accuracy Curve")
plt.legend()
plt.grid(True)
plt.savefig(r"D:\College\SEM7\Deep Learning\butterfly-vit\results\accuracy_curve.png", dpi=300)
plt.close()

print("Saved accuracy_curve.png and loss_curve.png")
