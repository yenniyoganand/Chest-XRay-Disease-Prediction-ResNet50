"""All settings live here. Edit DATASET_DIR first."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------- 1. DATASET PATH (EDIT THIS) ----------------
# Folder that directly contains: train/  val/  test/
# Use the r"..." prefix so Windows backslashes work.
DATASET_DIR = Path(r"C:\Users\BIT\Desktop\x-ray\chest_xray_5_diseases\chest_xray_5_diseases")

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# ---------------- 2. CLASSES ----------------
# Must match the folder names on disk EXACTLY (note the dataset's spelling TURBERCULOSIS).
# ImageFolder sorts folders alphabetically, which gives this same order.
CLASS_NAMES = ["COVID", "Lung_Opacity", "NORMAL", "PNEUMONIA", "TURBERCULOSIS"]
DISPLAY_NAMES = {
    "COVID": "COVID-19",
    "Lung_Opacity": "Lung Opacity",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TURBERCULOSIS": "Tuberculosis",
}
NUM_CLASSES = len(CLASS_NAMES)

# ---------------- 3. IMAGE / NORMALISATION ----------------
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # required by the pretrained ResNet50
IMAGENET_STD = [0.229, 0.224, 0.225]

# ---------------- 4. TRAINING ----------------
BATCH_SIZE = 32          # lower to 16 if you get "out of memory"
NUM_WORKERS = 2          # set to 0 if you see DataLoader errors on Windows
SEED = 42
EPOCHS_HEAD = 3          # phase 1: only the new final layer is trained
EPOCHS_FINETUNE = 7      # phase 2: layer4 + final layer are trained
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
USE_CLASS_WEIGHTS = True  # helps when classes have different image counts
FINE_TUNE = True          # set False to train only the final layer
PATIENCE = 4              # stop phase 2 early if val accuracy does not improve

# ---------------- 5. OUTPUT PATHS ----------------
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODEL_PATH = MODELS_DIR / "best_resnet50.pth"

# ---------------- 6. WEB APP ----------------
MAX_UPLOAD_MB = 10
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
