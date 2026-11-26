# Chest X-Ray Disease Classification Using Deep Learning and ResNet50

> **Educational project only.** Not a medical device, not clinically validated, never for diagnosis.

## Abstract
This project classifies chest X-ray images into five categories (COVID-19, Lung Opacity, Normal, Pneumonia, Tuberculosis) using ResNet50 transfer learning in PyTorch. A Flask web app lets a user upload an X-ray and see the predicted class with per-class probabilities. All reported metrics come from running `evaluate.py` on the held-out test folder.

## Problem statement
Reading chest X-rays takes expertise and time. This project explores whether a pretrained CNN can learn to separate several common chest conditions from labelled images, as a learning exercise in medical image classification.

## Objectives
1. Fine-tune a pretrained ResNet50 for 5-class chest X-ray classification.
2. Load a large local dataset batch-by-batch without filling RAM.
3. Evaluate honestly on a test set never used in training.
4. Deploy the model in a simple, responsive web interface.

## Dataset (as seen in the screenshots)
```
dataset/
  train/  COVID, Lung_Opacity, NORMAL, PNEUMONIA, TURBERCULOSIS
  val/    (same five folders)
  test/   (same five folders)
```
Folder names are used exactly as on disk (including the spelling `TURBERCULOSIS`). Class order (alphabetical, set by PyTorch `ImageFolder`): COVID=0, Lung_Opacity=1, NORMAL=2, PNEUMONIA=3, TURBERCULOSIS=4. The same list is stored inside the saved checkpoint so the web app always uses the same mapping.
Train, validation and test are separate folders, so test images never enter training. `train.py` prints image counts per class for each split and warns if the same file name appears in two splits.
If your dataset is still a `.zip`: right-click -> **Extract all**, then point `DATASET_DIR` at the extracted folder that directly contains `train`, `val`, `test`.
If you ever had only train and test, you would split a validation set out of **train** (e.g. 15%) and leave test untouched.

## Methodology
1. Resize to 224x224, convert to 3-channel RGB, normalise with ImageNet mean/std.
2. Augment **training images only** (small rotation, shift, zoom, brightness/contrast). No horizontal flip, because it would mirror the heart to the wrong side.
3. Phase 1: freeze ResNet50, train only the new final layer (Adam, lr 1e-3).
4. Phase 2: also unfreeze `layer4` and fine-tune (Adam, lr 1e-4) with early stopping.
5. Loss: CrossEntropyLoss with class weights (handles unequal class sizes). The checkpoint with the best **validation** accuracy is saved.
6. Evaluate once on the test folder.

## ResNet50 and transfer learning (simple version)
ResNet50 is a 50-layer CNN built from *residual blocks*: each block adds its input back to its output (a "skip connection"), which lets very deep networks train without the gradient vanishing. It was pretrained on ImageNet (1.2M everyday photos), so early layers already detect edges and textures. Transfer learning reuses those layers and replaces only the last layer (1000 outputs -> 5 outputs). This needs less data and training time than starting from random weights.

## Technologies
Python, PyTorch, torchvision, scikit-learn, matplotlib, Flask, HTML/CSS/JavaScript.

## Folder structure
```
Chest_XRay_ResNet50/
  config.py     settings: dataset path, classes, epochs, batch size
  dataset.py    lazy dataset loading, augmentation, corrupted-image handling, counts
  model.py      ResNet50 with 5-class head, freeze/unfreeze helpers
  train.py      two-phase training, saves best model + curves
  evaluate.py   test-set metrics, report, confusion matrix
  predict.py    loads checkpoint, predicts a single image (used by app)
  app.py        Flask server
  templates/index.html, static/css/style.css, static/js/script.js
  models/best_resnet50.pth      (created by train.py)
  results/                      (created by train.py / evaluate.py)
  requirements.txt, README.md, VIVA.md
```
Uploaded images are processed in memory and are not saved to disk.

## Installation and running (Windows + VS Code)
Open VS Code -> **File > Open Folder** -> the `Chest_XRay_ResNet50` folder. Open the terminal (**Terminal > New Terminal**, PowerShell).
```powershell
python --version                     # should be 3.9 - 3.12
python -m venv venv
venv\Scripts\activate                # (venv) now appears in the prompt
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.

Install PyTorch (pick one):
```powershell
pip install torch torchvision                                                    # CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # NVIDIA GPU
```
Then:
```powershell
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"    # True = GPU will be used
```
Set your dataset path: open `config.py` and edit `DATASET_DIR = Path(r"C:\Users\...\dataset")`.

## Training
```powershell
python train.py
```
The first run downloads the ResNet50 weights (~100 MB, needs internet). Expect a long run on CPU; a GPU is much faster. If you get an out-of-memory error, set `BATCH_SIZE = 16` in `config.py`; if DataLoader errors appear on Windows, set `NUM_WORKERS = 0`. To test quickly first, set `EPOCHS_HEAD = 1` and `EPOCHS_FINETUNE = 1`.
Outputs: `models/best_resnet50.pth`, `results/training_accuracy.png`, `results/training_loss.png`, `results/history.json`.

## Testing
```powershell
python evaluate.py
```
Outputs: `results/classification_report.txt`, `results/test_metrics.json`, `results/confusion_matrix.png`.
Single image: `python predict.py "C:\path\to\xray.png"`

## Web application
```powershell
python app.py
```
Open http://127.0.0.1:5000 in your browser, drag an X-ray into the upload box (or click to browse), press **Predict**, read the class, confidence and probability bars. **Upload another** and **Reset** clear the page. Stop the server with Ctrl+C.

## Results
Not included on purpose: no numbers are claimed until you train and test on your own dataset. After running `evaluate.py`, copy the figures from `results/` into your report. Report accuracy together with per-class recall, because overall accuracy can hide weak classes.

## Limitations
- Softmax confidence is not calibrated and not a probability of being correct.
- The model always picks one of five classes, even for images that are not chest X-rays or show other diseases.
- Public datasets often merge sources with different scanners; the model may learn dataset-specific cues instead of disease. It may perform worse on X-rays from other hospitals.
- No clinical validation, no explainability (e.g. Grad-CAM) included.
- Class names above are as labelled in the dataset; label quality was not verified.

## Future scope
Grad-CAM heatmaps, external-hospital validation, model comparison (DenseNet, EfficientNet), probability calibration, out-of-distribution detection, k-fold evaluation, deployment on a server.
