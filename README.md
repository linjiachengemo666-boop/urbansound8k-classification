# UrbanSound8K classification

Compare CNN, LSTM, CNN-LSTM and Transformer models on urban audio. The notebooks contain saved predictions, figures and experiment metadata. Open Overall_Comparison.ipynb to review the results without running training.

## Setup

Use Python 3.13 and extract the dataset next to the repository. The expected paths from the repository root are `../UrbanSound8K/metadata/UrbanSound8K.csv` and `../UrbanSound8K/audio/fold1/` through `fold10/`.

Run these commands in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Use the repository root as the notebook working directory. The recorded environment used matching PyTorch and torchaudio 2.11.0 CUDA 12.8 builds. The requirements file pins their base versions for portability.

## Experiments

- `Data_Processing_EDA.ipynb` explores the dataset and uses selected checkpoints.
- `cnn.ipynb`, `lstm.ipynb`, `cnn_lstm.ipynb` and `transformer.ipynb` contain model experiments, optimizer comparisons and SpecAugment runs.
- `Overall_Comparison.ipynb` reads saved notebook outputs and CSV logs. Keep the original outputs intact and use a separate working copy for new experiments. New runs generate timestamped directories, so update the saved paths when switching runs.
- `.\.venv\Scripts\python.exe main.py` trains the standalone CNN for 25 epochs, using fold 9 for validation and reserving fold 10 for testing. It saves training history and the best validation macro-F1 checkpoint under `outputs/`. The script does not evaluate the test set.

The tracked outputs cover the December 8 SpecAugment study (24 training histories and four selected checkpoints). For the archived December 2 and 7 experiments, use a separate checkout of [commit 5aa9826](https://github.com/linjiachengemo666-boop/urbansound8k-classification/tree/5aa98267bbb0ddeeb167422dd80713cb5136779d). Saved results live in `outputs/<model>_output/`. Each model has six folders (`Adam`, `AdamW`, `SGD`, `T1`, `T2`, `T3`). The selected run also contains its checkpoint. New training runs use separate timestamped paths to protect these results. New run directories and local environments are ignored by default.
