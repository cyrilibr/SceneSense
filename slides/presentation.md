# SceneSense — Presentation content

## 1. Objective (20 s)
Classify natural scenes into six categories and compare a custom CNN, regularization and transfer learning.

## 2. Dataset (35 s)
Intel Image Classification. 12,632 training / 1,402 validation / 3,000 test images. RGB, 160 × 160. Fixed stratified split. The test set is reserved for final evaluation.

## 3. CNN (45 s)
Show the actual architecture in `src/scenesense/models.py`: Conv2D (32, 64, 128), ReLU, max pooling, global average pooling, Dense(128), softmax(6). Explain that the first convolution has 896 parameters.

## 4. Training (40 s)
Show `compile_model()` and `model.fit()` in the source code. Adam, sparse categorical cross-entropy, batch size 32. Explain gradients, learning rate, early stopping and selection by validation loss.

## 5. Regularization (40 s)
E1: 86.45%; E2: 81.38%; E3: 83.59% (validation accuracy at selected checkpoints). Augmentation did not improve accuracy in this run. Dropout partially improved E2. Show the real training and validation curves.

## 6. Transfer learning (45 s)
Show `build_mobilenet()` and `enable_fine_tuning()`. E4 freezes the ImageNet backbone; E5 adjusts some of the last layers with learning rate 0.00001. BatchNormalization remains frozen. Explain the [-1, 1] normalization.

## 7. Validation results (40 s)
E4: 91.87%; E5: 92.30%. E5 has the lowest validation loss (0.2047). Explain that these are the accuracies of the checkpoints selected by loss, not the maximum accuracies during training.

## 8. Test results and limitations (40 s)
92.63% test accuracy, macro-F1 0.9275. Show the confusion matrix: 97 glacier/mountain errors and 72 buildings/street errors. Only one run per configuration; the small fine-tuning improvement is not guaranteed. All runs used Adam.

## 9. Conclusion (20 s)
The transfer-learning approach performed best in this experiment. Regularization does not always improve accuracy. We learned to compare models on validation data and evaluate the selected model on a separate test set.

Use `results/figures/training_curves.svg` and `results/evaluation/test_mobilenet_finetune/confusion_matrix.png` for the figures. Total planned duration: 5 min 25 s.
