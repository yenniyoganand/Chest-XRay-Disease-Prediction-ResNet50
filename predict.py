"""Prediction helper used by the Flask app. CLI: python predict.py image_path"""
import sys
from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms

import config
from model import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run train.py first.")
    ckpt = torch.load(config.MODEL_PATH, map_location=DEVICE)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    # Same preprocessing as the validation/test pipeline in dataset.py
    tf = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, tf, ckpt["class_names"]


def predict_image(file_or_path):
    """Accepts a file path or file-like object. Returns a dict with the prediction."""
    model, tf, class_names = load_model()
    img = Image.open(file_or_path)
    img.load()
    img = img.convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    best = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "label": config.DISPLAY_NAMES.get(class_names[best], class_names[best]),
        "confidence": round(probs[best] * 100, 2),
        "probabilities": {config.DISPLAY_NAMES.get(c, c): round(p * 100, 2)
                          for c, p in zip(class_names, probs)},
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path\\to\\image.png")
        sys.exit(1)
    print(predict_image(sys.argv[1]))
