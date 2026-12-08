# SceneSense

ESILV A4 â€” Deep Learning project

**Project team:** Cyril IBRAHIM, Valentin FOURNEL, Noham SANTENAC, Ismael Wane

## Objective
Classify six scene categories and compare a custom CNN with MobileNetV2 pretrained on ImageNet. Study augmentation, dropout and fine-tuning.

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification): buildings, forest, glacier, mountain, sea and street. RGB images resized to 160 Ã— 160. Fixed stratified split (seed 42): 12,632 training, 1,402 validation, 3,000 official test images. CNN normalization is [0, 1]; MobileNetV2 normalization is [-1, 1].

## Results
The original run was completed on 20 November 2026 and repeated on 7 December 2026 with the same five configurations and identical dataset split. The checkpoint of each experiment is selected by minimum validation loss.

| Experiment | Nov. accuracy | Dec. accuracy | Nov. loss | Dec. loss |
| --- | ---: | ---: | ---: | ---: |
| E1: CNN | 86.45% | 86.52% | 0.3748 | 0.3860 |
| E2: Augmentation | 81.38% | 81.53% | 0.5004 | 0.4990 |
| E3: Dropout | 83.59% | 83.24% | 0.4390 | 0.4471 |
| E4: Frozen MobileNetV2 | 91.87% | 91.87% | 0.2248 | 0.2248 |
| E5: Fine-tuning | 92.30% | 92.37% | 0.2047 | 0.2042 |

Fine-tuned MobileNetV2 was selected in both runs. Both test accuracies are 92.63% (2,779/3,000); macro-F1 is 0.92747 in November and 0.92744 in December. Validation accuracy differs by at most 0.36 percentage points across the two runs.

Augmentation reduced validation accuracy in both runs; adding dropout partially improved it. Transfer learning performed best. The small fine-tuning gain should not be overinterpreted. The two runs use the same test split, not two independent test sets.

- [Report (PDF)](docs/SceneSense_rapport.pdf)
- [Presentation (PowerPoint)](slides/SceneSense_presentation.pptx)
- [Original measurements](results/)
- [Reproduction measurements and environment](results/reproduction/)

## Run
Use Google Colab with a GPU or a compatible local TensorFlow installation. Run these commands from the repository root (prefix shell commands with `!` in Colab):

```bash
pip install -r requirements-colab.txt
pip install -e .
python scripts/download_dataset.py
```

If Kaggle download fails, place the `seg_train` and `seg_test` folders in `data/intel-image-classification/`. Open the four notebooks in order. The notebooks show recorded results and optional training code; retraining is disabled by default.

To reproduce the experiments in a new directory:

```bash
python -m scenesense.cli --output-dir runs/new_run prepare
python -m scenesense.cli --output-dir runs/new_run train-all
python -m scenesense.cli --output-dir runs/new_run plot
python -m scenesense.cli --output-dir runs/new_run evaluate
```

The final trained MobileNetV2 model is available in [GitHub Releases](https://github.com/cyrilibr/SceneSense/releases/tag/v1.0.0). Download the model and use it without retraining. For local inference, copy `mobilenet_finetune.keras` to `results/reproduction/models/` and run:

```bash
python -m scenesense.cli --output-dir results/reproduction predict path/to/image.jpg
```

The test set is evaluated only after model selection. Exact numerical reproduction across environments is not guaranteed. The December run used a Tesla T4, TensorFlow 2.21.0 and Keras 3.13.2; the full environment and training commit are recorded.

## Tests

```bash
pip install -e ".[torch,test]"
KERAS_BACKEND=torch python -m pytest -q
python scripts/check_project.py
```

On PowerShell, use `$env:KERAS_BACKEND = "torch"` before running pytest. Tests use synthetic data, not the full Intel dataset.

## References
- ESILV Deep Learning course, chapters 1â€“4 (CNN lecture).
- [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
- [Keras transfer learning](https://keras.io/guides/transfer_learning/)

