# SceneSense — Scene image classification

ESILV A4 — Deep Learning

## 1. Objective

We want to classify images into six scene categories. We compare our own CNN with a pretrained model and study how data augmentation, dropout and fine-tuning affect the results.

## 2. Dataset

We use Intel Image Classification (buildings, forest, glacier, mountain, sea and street). We split the original 14,034 training images into 12,632 training and 1,402 validation images, keeping the class proportions approximately the same. The 3,000 official test images are kept for the final evaluation. The split uses seed 42.

Images are resized to 160 × 160 pixels and converted to RGB. This size is close to the original images and keeps the computation reasonable. Pixels are scaled to [0, 1] for the CNN and [-1, 1] for MobileNetV2.

## 3. Custom CNN

Our CNN uses three convolution layers with 32, 64 and 128 filters of size 3 × 3. Each is followed by max pooling (2 × 2). ReLU introduces non-linearity. Global average pooling reduces the feature maps, then a dense layer with 128 neurons and a softmax layer with six outputs classify the image.

The first convolution has (3 × 3 × 3 + 1) × 32 = 896 parameters, including biases. The full model has 110,534 trainable parameters.

We use sparse categorical cross-entropy because the labels are integer class IDs. Adam updates the weights using gradients obtained by backpropagation. We use batches of 32 and an initial learning rate of 0.001. Early stopping and model checkpointing monitor validation loss; the learning rate decreases when validation loss stops improving.

## 4. Experiments

E1 is the baseline. E2 adds horizontal flips, small rotations and zooms during training. E3 adds dropout of 0.3 to E2. These methods are intended to reduce overfitting.

For E4, we use MobileNetV2 with ImageNet weights and train a new classification head while keeping the backbone frozen. For E5, we load the best E4 checkpoint, consider the last 25 backbone layers for fine-tuning and keep BatchNormalization layers frozen. We use a lower learning rate of 0.00001.

## 5. Results

Recorded on 20 November 2026. The checkpoint for each experiment is selected using its minimum validation loss.

| Experiment | Validation accuracy | Validation loss | Epochs |
| --- | ---: | ---: | ---: |
| E1: CNN | 86.45% | 0.3748 | 25 |
| E2: Augmentation | 81.38% | 0.5004 | 25 |
| E3: E2 + dropout | 83.59% | 0.4390 | 24 |
| E4: Frozen MobileNetV2 | 91.87% | 0.2248 | 14 |
| E5: Fine-tuning | 92.30% | 0.2047 | 9 |

![Training and validation curves](../results/figures/training_curves.svg)

Augmentation reduced validation accuracy in this run. Dropout improved E2 but did not exceed E1. The transfer-learning approach performed better than the custom CNN. Fine-tuning slightly improved E4, by 0.43 percentage points at the selected checkpoints.

## 6. Final evaluation

We chose E5 based on its validation loss, before evaluating the test set. It correctly classified 2,779 of 3,000 images (92.63% accuracy, macro-F1 0.9275).

![Confusion matrix](../results/evaluation/test_mobilenet_finetune/confusion_matrix.png)

There were 221 incorrect predictions. Glacier and mountain account for 97 errors, and buildings and street for 72. These categories share visual features. Forest recall is 98.95%, while glacier recall is 87.16%.

## 7. Discussion and conclusion

The transfer-learning approach achieved the best result in our experiments. Augmentation did not improve our CNN in this run. Possible reasons include the transformations, training time and learning-rate changes, but we did not test these explanations separately.

We trained each configuration once. A small gain may depend on the random initialization or training conditions. E4 also differs from E1 in architecture and regularization, so the improvement cannot be attributed only to pretraining. All experiments use Adam; we did not compare optimizers. The split uses a fixed seed, but exact hardware and library versions for the original training run are not recorded.

## References

- ESILV Deep Learning course, chapters 1–4.
- [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
- [Keras transfer learning](https://keras.io/guides/transfer_learning/).
- [Keras MobileNet](https://keras.io/api/applications/mobilenet/).

The original measurements are available in the results directory. The trained checkpoints are stored separately and are not included in this repository.
