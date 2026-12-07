# SceneSense — Scene image classification
ESILV A4 — Deep Learning

**Project team:** Cyril IBRAHIM, Valentin FOURNEL, Noham SANTENAC, Ismael Wane

## Objective and dataset
We classify images into six categories: buildings, forest, glacier, mountain, sea and street. We use 12,632 training images, 1,402 validation images and 3,000 official test images from Intel Image Classification. RGB images are resized to 160 × 160. The split is stratified with seed 42. The test set remains separate during training and selection.

## Custom CNN
Three 3 × 3 convolution layers (32, 64, 128 filters) use stride 1, same padding and ReLU. Each is followed by 2 × 2 max pooling, reducing the spatial dimensions from 160 to 80, 40 and 20. Global average pooling, Dense(128) and Dense(6, softmax) classify the images. The first convolution has (3 × 3 × 3 + 1) × 32 = 896 parameters. The total is 110,534. Parameter sharing means the same filter weights and bias are used at every spatial position. Pixels are scaled to [0, 1].

## Training and transfer learning
Adam, sparse categorical cross-entropy, batch size 32. The initial learning rate is 0.001. Early stopping and model checkpointing use validation loss. E1 is the baseline; E2 adds horizontal flips, small rotations and zooms; E3 adds dropout of 0.3. E4 uses frozen ImageNet MobileNetV2, augmentation, global average pooling, dropout of 0.2 and a six-class head. Its inputs are scaled to [-1, 1]. E5 starts from the E4 checkpoint and fine-tunes some of the last 25 backbone layers with learning rate 0.00001; BatchNormalization layers remain frozen.

## Results and reproducibility
The original run was completed on 20 November 2026 and repeated on 7 December 2026 with the same five configurations and identical dataset split. The checkpoint of each experiment is selected by minimum validation loss.

| Experiment | Nov. accuracy | Dec. accuracy | Nov. loss | Dec. loss |
| --- | ---: | ---: | ---: | ---: |
| E1: CNN | 86.45% | 86.52% | 0.3748 | 0.3860 |
| E2: Augmentation | 81.38% | 81.53% | 0.5004 | 0.4990 |
| E3: Dropout | 83.59% | 83.24% | 0.4390 | 0.4471 |
| E4: Frozen MobileNetV2 | 91.87% | 91.87% | 0.2248 | 0.2248 |
| E5: Fine-tuning | 92.30% | 92.37% | 0.2047 | 0.2042 |

Fine-tuned MobileNetV2 was selected in both runs. Both test accuracies are 92.63% (2,779/3,000); macro-F1 is 0.92747 in November and 0.92744 in December. Validation accuracy differs by at most 0.36 percentage points across the two runs.

![Original training curves](../results/figures/training_curves.svg)

![December validation loss](../results/reproduction/validation_curves.png)

## Test evaluation and limitations
The December confusion matrix shows 221 errors: 97 glacier/mountain errors and 72 buildings/street errors. Forest recall is 98.95%; glacier recall is 87.16%.

![December confusion matrix](../results/reproduction/evaluation/test_mobilenet_finetune/confusion_matrix.png)

Augmentation did not improve our CNN in either run. Dropout partially improved E2. The transfer-learning approach performed best, although the architectures and regularization differ, so the improvement cannot be attributed only to pretraining. The fine-tuning gain is small. Two runs using the same split are useful for reproducibility but do not establish statistical significance. All experiments use Adam; no optimizer comparison was performed. The December environment and training commit are stored with the reproduction files.

## References
ESILV Deep Learning course (CNN lecture); Intel Image Classification (Kaggle); Keras transfer learning guide.
