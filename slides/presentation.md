# SceneSense — Presentation

**Project team:** Cyril IBRAHIM, Valentin FOURNEL, Noham SANTENAC, Ismael Wane

1. Objective: six-class classification; compare CNN, regularization and transfer learning.
2. Dataset: 12,632 / 1,402 / 3,000 images, RGB 160 × 160, fixed split, separate test set.
3. CNN: three Conv-ReLU-Pool blocks, 160 → 80 → 40 → 20, GAP, dense, softmax. First convolution: 896 parameters; total 110,534. Explain parameter sharing.
4. Training: show compile_model and model.fit; Adam, sparse cross-entropy, batch size 32, early stopping.
5. Original regularization results: 86.45%, 81.38%, 83.59% at minimum-loss checkpoints. Augmentation reduced accuracy; dropout partially improved it.
6. Transfer learning: frozen MobileNetV2 (91.87%) and fine-tuning (92.30%) in original run. BatchNorm frozen, LR 1e-5.
7. Model selection: minimum validation loss, E5. Original loss 0.2047; reproduced loss 0.2042.
8. Test and reproduction: both runs 92.63%; December macro-F1 0.92744. Same split; not independent test sets. Two runs do not establish significance.
9. Conclusion: transfer learning performed best in both runs; regularization did not always help.
