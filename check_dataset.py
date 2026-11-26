from config import TRAIN_DIR, VAL_DIR, TEST_DIR, CLASS_NAMES
for name, path in [
    ("Train", TRAIN_DIR),
    ("Validation", VAL_DIR),
    ("Test", TEST_DIR)
]:
    print(f"\n{name}: {path}")
    print("Exists:", path.exists())

    if path.exists():
        for class_name in CLASS_NAMES:
            folder = path / class_name

            if folder.exists():
                images = list(folder.glob("*"))
                print(f"{class_name}: {len(images)}")
            else:
                print(f"{class_name}: MISSING")