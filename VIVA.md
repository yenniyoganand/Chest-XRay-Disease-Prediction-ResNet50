# Viva Questions and Answers

**1. What is transfer learning?** Reusing a network pretrained on a large dataset (ImageNet) and adapting it to a new task. Early layers already detect edges and textures, so we need less data and time.

**2. Why ResNet50?** Its residual (skip) connections allow deep networks to train without vanishing gradients, and it is a strong, standard baseline with pretrained weights available.

**3. What is a residual block?** A block that computes F(x) and outputs F(x) + x. The skip path lets gradients flow directly and makes learning small corrections easier.

**4. What did you change in ResNet50?** Replaced the final fully connected layer (1000 outputs) with Dropout + Linear(2048 -> 5).

**5. Why freeze the backbone first?** The new final layer starts random; training it first avoids large random gradients damaging pretrained weights. Then `layer4` is unfrozen with a smaller learning rate to adapt high-level features.

**6. Why 224x224 and ImageNet normalisation?** ResNet50 was pretrained with that input size and mean/std; matching them keeps inputs in the distribution the weights expect.

**7. Why convert grayscale X-rays to RGB?** The pretrained first layer expects 3 channels; the single channel is replicated.

**8. Why train/validation/test splits?** Train fits weights, validation selects the best epoch and tunes settings, test gives an unbiased final estimate. Using test data for training or selection is data leakage.

**9. Which augmentations and why no flip?** Small rotation, shift, zoom, brightness/contrast to improve robustness. Horizontal flip is avoided as it mirrors anatomy (heart position) unrealistically. Augmentation is applied only to training data.

**10. Why class weights?** If some classes have fewer images, the loss would favour majority classes; weights make mistakes on rare classes cost more.

**11. What is CrossEntropyLoss?** Softmax followed by negative log-likelihood; it penalises low probability on the true class. It expects raw logits.

**12. Why Adam?** Adaptive per-parameter learning rates give fast, stable convergence with little tuning.

**13. Accuracy, precision, recall, F1?** Accuracy = correct/total. Precision = TP/(TP+FP). Recall = TP/(TP+FN). F1 = harmonic mean of precision and recall. Macro averages classes equally; weighted averages by class size.

**14. Why is accuracy alone not enough?** With imbalance or critical classes, a high overall accuracy can hide poor recall for one disease. In medicine, missed cases (low recall) matter.

**15. What does the confusion matrix show?** Rows are true classes, columns predicted; off-diagonal cells show which diseases get confused.

**16. How do you detect overfitting?** Training accuracy keeps rising while validation accuracy stalls or drops (the curves diverge). Remedies: augmentation, dropout, weight decay, early stopping.

**17. How does the dataset load without using all the RAM?** `ImageFolder` stores only file paths; the DataLoader reads and transforms images batch by batch from disk.

**18. How are corrupted images handled?** The dataset catches read errors, prints a warning and returns nothing for that image; the custom collate function drops it from the batch.

**19. How does the web app predict?** It reads the upload in memory, applies the same eval preprocessing, runs the model, applies softmax, and returns the top class plus all five probabilities.

**20. Is the confidence a true probability?** No. Softmax scores are not calibrated and can be high even for wrong or out-of-distribution inputs.

**21. Limitations?** Not clinically validated, dataset bias/label noise, possible poor generalisation to other hospitals, forced choice among five classes, no explainability.

**22. How would you improve it?** Grad-CAM, external validation, other architectures, calibration, out-of-distribution detection, cross-validation.
