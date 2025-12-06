import torch
import timm
from torchvision import transforms
from PIL import Image
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

MODEL_PATH = r"D:\College\SEM7\Deep Learning\butterfly-vit\results\best_vit_model.pth"
TRAIN_DIR = r"D:\College\SEM7\Deep Learning\butterfly-vit\data\train"  # to load class names automatically

class_names = sorted(os.listdir(TRAIN_DIR))

tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.1)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# Load model
model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=100)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def predict(image_path, topk=5):
    img = Image.open(image_path).convert("RGB")
    img = tfms(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_idxs = probs.topk(topk)

    top_probs = top_probs.cpu().numpy()[0]
    top_idxs = top_idxs.cpu().numpy()[0]

    print("\nPredictions for:", image_path)
    for p, idx in zip(top_probs, top_idxs):
        print(f"{class_names[idx]} -> {p*100:.2f}%")

    return class_names[top_idxs[0]]

if __name__ == "__main__":
    test_img = r"D:\College\SEM7\Deep Learning\butterfly-vit\data\valid\BLUE SPOTTED CROW\5.jpg" #validate, change as per
    predict(test_img)
