"""Evaluate the saved model on the TEST set. Run:  python evaluate.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from tqdm import tqdm

import config
from dataset import get_loaders, print_counts
from model import build_model


def main():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"{config.MODEL_PATH} not found. Run train.py first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(config.MODEL_PATH, map_location=device)
    class_names = ckpt["class_names"]

    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    data = get_loaders(need_train=False, need_val=False, need_test=True)
    print_counts("TEST", data["test_ds"])

    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in tqdm(data["test"], desc="testing"):
            if batch is None:
                continue
            x, y = batch
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            y_pred.extend(pred.tolist()); y_true.extend(y.numpy().tolist())

    acc = accuracy_score(y_true, y_pred)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))

    config.RESULTS_DIR.mkdir(exist_ok=True)
    summary = (f"Test images evaluated: {len(y_true)}\n"
               f"Accuracy: {acc:.4f}\n"
               f"Macro    precision {p_m:.4f} | recall {r_m:.4f} | F1 {f_m:.4f}\n"
               f"Weighted precision {p_w:.4f} | recall {r_w:.4f} | F1 {f_w:.4f}\n\n")
    (config.RESULTS_DIR / "classification_report.txt").write_text(summary + report, encoding="utf-8")
    with open(config.RESULTS_DIR / "test_metrics.json", "w") as f:
        json.dump({"n_images": len(y_true), "accuracy": acc,
                   "macro": {"precision": p_m, "recall": r_m, "f1": f_m},
                   "weighted": {"precision": p_w, "recall": r_w, "f1": f_w}}, f, indent=2)
    print("\n" + summary + report)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    for ax, mat, title, fmt in [(axes[0], cm, "Confusion matrix (counts)", "d"),
                                (axes[1], cm_norm, "Confusion matrix (row-normalised)", ".2f")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
    print("\nSaved results to:", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
