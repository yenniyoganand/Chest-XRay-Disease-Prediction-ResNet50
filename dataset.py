"""Lazy (batch-wise) dataset loading. Images are read from disk only when a batch needs them."""
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from torchvision import datasets, transforms

import config


def get_transforms(train: bool):
    norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    if train:
        # Mild augmentation, training only. No horizontal flip: it would move the heart
        # to the wrong side, which is not a realistic chest X-ray.
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomRotation(8),
            transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        norm,
    ])


class SafeImageFolder(datasets.ImageFolder):
    """ImageFolder that skips unreadable/corrupted images instead of crashing."""

    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            img = self.loader(path)  # opens and converts to RGB (X-rays become 3-channel)
        except Exception as e:
            print(f"[WARNING] Skipping unreadable image: {path} ({e})")
            return None
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def safe_collate(batch):
    batch = [b for b in batch if b is not None]
    return default_collate(batch) if batch else None


def _check_folder(folder):
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}\nEdit DATASET_DIR in config.py "
            f"(it must contain train, val and test folders)."
        )


def make_dataset(folder, train: bool):
    _check_folder(folder)
    ds = SafeImageFolder(str(folder), transform=get_transforms(train))
    if ds.classes != config.CLASS_NAMES:
        raise ValueError(
            f"Class folders in {folder} are {ds.classes}\n"
            f"but config.CLASS_NAMES is {config.CLASS_NAMES}. Fix config.py."
        )
    return ds


def count_per_class(ds):
    counts = {c: 0 for c in ds.classes}
    for _, t in ds.samples:
        counts[ds.classes[t]] += 1
    return counts


def print_counts(name, ds):
    counts = count_per_class(ds)
    print(f"\n{name}: {len(ds)} images")
    for c, n in counts.items():
        print(f"   {c:<15} {n}")


def check_leakage(train_ds, val_ds, test_ds):
    """Warn if the same file NAME appears in more than one split (possible duplicates)."""
    import os
    names = lambda ds: {os.path.basename(p) for p, _ in ds.samples}
    tr, va, te = names(train_ds), names(val_ds), names(test_ds)
    for a, b, label in [(tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")]:
        overlap = len(a & b)
        if overlap:
            print(f"[WARNING] {overlap} identical file names appear in both {label}. "
                  f"This may be harmless (same naming scheme) or duplicate images.")
    print("Leakage check finished (splits are read from separate folders; test is never used in training).")


def get_loaders(need_train=True, need_val=True, need_test=True):
    pin = torch.cuda.is_available()
    kw = dict(batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS,
              pin_memory=pin, collate_fn=safe_collate)
    out = {}
    if need_train:
        out["train_ds"] = make_dataset(config.TRAIN_DIR, True)
        out["train"] = DataLoader(out["train_ds"], shuffle=True, **kw)
    if need_val:
        out["val_ds"] = make_dataset(config.VAL_DIR, False)
        out["val"] = DataLoader(out["val_ds"], shuffle=False, **kw)
    if need_test:
        out["test_ds"] = make_dataset(config.TEST_DIR, False)
        out["test"] = DataLoader(out["test_ds"], shuffle=False, **kw)
    return out
