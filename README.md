# SceneSense

ESILV A4 — Deep Learning project

## Objective

We classify images into six scene categories and compare a CNN trained from scratch with MobileNetV2 pretrained on ImageNet. We also study data augmentation, dropout and fine-tuning.

## Dataset

We use [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The classes are buildings, forest, glacier, mountain, sea and street.

| Split | Images |
| --- | ---: |
| Training | 12,632 |
| Validation | 1,402 |
| Test | 3,000 |

We split the original training set by class (approximately 90/10, seed 42). The original test set is kept separate. Images are resized to 160 × 160 in RGB. The CNN scales pixels to [0, 1]; MobileNetV2 scales them to [-1, 1].

## Results

Recorded on 20 November 2026. All values below are from the checkpoint with the lowest validation loss in each experiment.

| Experiment | Validation accuracy | Validation loss |
| --- | ---: | ---: |
| E1: CNN | 86.45% | 0.3748 |
| E2: CNN + augmentation | 81.38% | 0.5004 |
| E3: E2 + dropout | 83.59% | 0.4390 |
| E4: Frozen MobileNetV2 | 91.87% | 0.2248 |
| E5: Fine-tuned MobileNetV2 | 92.30% | 0.2047 |

E5 was selected using validation loss. Its test accuracy is 92.63% (2,779/3,000) and macro-F1 is 0.9275. Augmentation reduced accuracy in this run; dropout partially improved it. Fine-tuning gave a small improvement over E4. We ran each configuration once, so these results do not prove that the same improvements always occur.

See [report](docs/rapport.md), [training curves](results/figures/training_curves.svg) and [test results](results/evaluation/test_mobilenet_finetune/). Recorded CSV and JSON files are kept in `results/`.

## Run the project

Use Python 3.11 or Google Colab with a GPU. In Colab, run these shell commands in cells with a leading `!`; clone the repository and use `%cd SceneSense` before installing. Locally, run them in a terminal:

```bash
git clone https://github.com/cyrilibr/SceneSense.git
cd SceneSense
git checkout academic-review
pip install -r requirements-colab.txt
pip install -e .
python scripts/download_dataset.py
```

If Kaggle download fails, download the dataset manually. Place the original `seg_train` and `seg_test` folders under `data/intel-image-classification/`. Each must contain the six class folders (one extra nested folder of the same name is accepted).

Open the four notebooks in order. Their default mode reads the recorded results without retraining. To reproduce the experiments, use the commands below. New results go to a separate directory so the original measurements are not overwritten:

```bash
python -m scenesense.cli --output-dir runs/reproduction prepare
python -m scenesense.cli --output-dir runs/reproduction train-all
python -m scenesense.cli --output-dir runs/reproduction plot
python -m scenesense.cli --output-dir runs/reproduction evaluate
```

The test command selects the model with the lowest validation loss. Only evaluate the test set after model selection. Training takes time and requires access to ImageNet weights. Exact numerical reproduction is not guaranteed across hardware and library versions.

The original trained weights are not included in GitHub. They were kept separately on Google Drive, but no verified download link is currently available. For immediate inference, obtain the original checkpoint from the project authors and place it at `results/models/mobilenet_finetune.keras`, or train the models using the commands above.

```bash
python -m scenesense.cli predict path/to/image.jpg
```

For a newly trained model, add `--output-dir runs/reproduction` before `predict`.

## Files

- `notebooks/`: dataset, CNN, transfer learning and results.
- `src/scenesense/`: model, training and evaluation code.
- `results/`: original measurements.
- `docs/rapport.md`: revised English report.
- `slides/presentation.md`: revised English presentation content.
- The existing French PDF report and PPTX presentation are retained as reference copies; use the revised English content for the final presentation.

## Tests

```bash
pip install -e '.[torch,test]'
KERAS_BACKEND=torch python -m pytest -q
```

On PowerShell, set `$env:KERAS_BACKEND = "torch"` before running `python -m pytest -q`. These tests use small synthetic images and do not verify the full scientific training run.

## References

- Deep Learning course, chapters 1–4 (ESILV).
- [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/).
- [Keras MobileNet models](https://keras.io/api/applications/mobilenet/).
