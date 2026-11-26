"""Train ResNet50. Run:  python train.py"""
import copy, json, random, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import config
from dataset import get_loaders, print_counts, check_leakage, count_per_class
from model import build_model, freeze_backbone, unfreeze_for_finetune


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, leave=False, desc="train" if training else "val  "):
            if batch is None:      # whole batch was corrupted
                continue
            x, y = batch
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def save_plots(h):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    ep = range(1, len(h["train_acc"]) + 1)
    for key, title, fname in [("acc", "Accuracy", "training_accuracy.png"),
                              ("loss", "Loss", "training_loss.png")]:
        plt.figure(figsize=(7, 4.5))
        plt.plot(ep, h[f"train_{key}"], marker="o", label=f"Training {title.lower()}")
        plt.plot(ep, h[f"val_{key}"], marker="o", label=f"Validation {title.lower()}")
        plt.xlabel("Epoch"); plt.ylabel(title); plt.title(f"Training vs Validation {title}")
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(config.RESULTS_DIR / fname, dpi=150); plt.close()


def main():
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print("Device:", device, "|", torch.cuda.get_device_name(0) if use_amp else "CPU (training will be slow)")

    data = get_loaders(need_test=True)
    for name, key in [("TRAIN", "train_ds"), ("VALIDATION", "val_ds"), ("TEST", "test_ds")]:
        print_counts(name, data[key])
    check_leakage(data["train_ds"], data["val_ds"], data["test_ds"])

    model = build_model(pretrained=True).to(device)

    weights = None
    if config.USE_CLASS_WEIGHTS:
        counts = count_per_class(data["train_ds"])
        n = np.array([counts[c] for c in config.CLASS_NAMES], dtype=np.float32)
        weights = torch.tensor(n.sum() / (len(n) * n), dtype=torch.float32).to(device)
        print("\nClass weights:", dict(zip(config.CLASS_NAMES, weights.cpu().numpy().round(3))))
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    phases = [("Phase 1: train final layer", config.EPOCHS_HEAD, config.LR_HEAD, False)]
    if config.FINE_TUNE and config.EPOCHS_FINETUNE > 0:
        phases.append(("Phase 2: fine-tune layer4 + final layer", config.EPOCHS_FINETUNE, config.LR_FINETUNE, True))

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, best_epoch, epoch_no = 0.0, None, 0, 0
    config.MODELS_DIR.mkdir(exist_ok=True)
    start = time.time()

    for phase_name, n_epochs, lr, finetune in phases:
        print(f"\n===== {phase_name} =====")
        freeze_backbone(model)
        if finetune:
            unfreeze_for_finetune(model)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=config.WEIGHT_DECAY)
        stale = 0
        for _ in range(n_epochs):
            epoch_no += 1
            tl, ta = run_epoch(model, data["train"], criterion, device, optimizer, scaler, use_amp)
            vl, va = run_epoch(model, data["val"], criterion, device, use_amp=use_amp)
            for k, v in zip(hist, (tl, ta, vl, va)):
                hist[k].append(v)
            print(f"Epoch {epoch_no:02d} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}")
            if va > best_acc:
                best_acc, best_epoch, stale = va, epoch_no, 0
                best_state = copy.deepcopy(model.state_dict())
                torch.save({
                    "model_state": best_state,
                    "class_names": config.CLASS_NAMES,
                    "img_size": config.IMG_SIZE,
                    "mean": config.IMAGENET_MEAN,
                    "std": config.IMAGENET_STD,
                    "best_val_acc": best_acc,
                    "epoch": epoch_no,
                }, config.MODEL_PATH)
                print(f"   -> best model saved (val acc {best_acc:.4f})")
            else:
                stale += 1
                if finetune and stale >= config.PATIENCE:
                    print("   early stopping: validation accuracy stopped improving")
                    break
        if best_state is not None:       # start next phase from the best weights so far
            model.load_state_dict(best_state)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / "history.json", "w") as f:
        json.dump(hist, f, indent=2)
    save_plots(hist)
    print(f"\nTraining finished in {(time.time() - start) / 60:.1f} min. "
          f"Best val acc {best_acc:.4f} at epoch {best_epoch}.")
    print("Model saved to:", config.MODEL_PATH)
    print("Next step: python evaluate.py")


if __name__ == "__main__":
    main()
