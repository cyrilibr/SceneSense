# Reproduction — 7 December 2026
The recorded outputs in this folder are from a second training run, using the same split and configurations as the November run. The split file matches the original Git blob exactly. `commit.txt` records the code used to train the models. The Keras checkpoint files are stored locally / on Google Drive and excluded from GitHub by default. The full environment is a record of the Colab runtime, not a portable installation requirements file.

## Training environment

The December run used Google Colab (Python 3.13) and an NVIDIA Tesla T4 GPU. Main project packages recorded in `environment.txt`:

| Package | Version |
| --- | --- |
| TensorFlow | 2.21.0 |
| Keras | 3.13.2 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| Pillow | 11.3.0 |
| Matplotlib | 3.10.0 |
| scikit-learn | 1.6.1 |
| kagglehub | 1.0.3 |

Use `requirements-colab.txt` in the repository root to install the project. The full Colab package snapshot is retained unchanged for provenance; it includes unrelated preinstalled packages that are not dependencies of SceneSense.
