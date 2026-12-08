# DL Models Analysis

Four neural networks classify UrbanSound8K clips into ten sound classes. **CNN-LSTM achieved the highest test macro-F1 (0.7537) and accuracy (74.31%)** on the shared set of 837 clips. Transformer led on validation macro-F1 (0.7685) and ranked third on the test set.

Start with [Overall Comparison](Overall_Comparison.ipynb) for the figures, per-class scores and error analysis. [Data Processing and EDA](Data_Processing_EDA.ipynb) explains the dataset and preprocessing. Both notebooks contain saved results that you can inspect without training.

## Model comparison

Each model has six 40-epoch SpecAugment runs. The first three compare Adam, AdamW and SGD. Trials T1, T2 and T3 then vary the learning rate or dropout. Each row shows the checkpoint selected by validation macro-F1. The model links open the notebooks and the run links open the selected checkpoints and logs.

| Model | Run | Epoch | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| [CNN-LSTM](cnn_lstm.ipynb) | [T3](outputs/cnn_lstm_output/T3/) | 40 | 0.7608 | **74.31%** | **0.7537** |
| [CNN](cnn.ipynb) | [AdamW](outputs/cnn_output/AdamW/) | 31 | 0.7474 | 72.88% | 0.7400 |
| [Transformer](transformer.ipynb) | [T3](outputs/transformer_output/T3/) | 25 | **0.7685** | 64.99% | 0.6713 |
| [LSTM](lstm.ipynb) | [T3](outputs/lstm_output/T3/) | 35 | 0.6710 | 55.44% | 0.5843 |

The split keeps recordings from the same source together. Folds 1–8 supply 7,000 training clips after filtering, fold 9 supplies 816 validation clips and fold 10 supplies 837 test clips. Macro-F1 gives each class equal weight. These scores describe one fixed split. Earlier experiments also used fold 10, so the comparison has prior test exposure.

## Run locally

Use Python 3.13. Extract UrbanSound8K beside the repository so the metadata is at `../UrbanSound8K/metadata/UrbanSound8K.csv` and the audio folders are at `../UrbanSound8K/audio/fold1/` through `fold10/`. Run the following in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

The recorded environment used PyTorch and torchaudio 2.11.0 with CUDA 12.8. [requirements.txt](requirements.txt) pins the base versions.

### Review the saved experiments

Use the repository root as the notebook working directory. Each [model output directory](outputs/) contains six training histories and one selected checkpoint. Test predictions are stored in the four model notebooks. Keep their saved cell outputs intact because the comparison notebook reads them directly.

Run the main analysis sections in order. Use a separate copy for optional training cells, which create timestamped directories. To run the **Archive** sections without SpecAugment, use a separate checkout of [the earlier experiments](https://github.com/linjiachengemo666-boop/urbansound8k-classification/tree/5aa98267bbb0ddeeb167422dd80713cb5136779d).

### Train the standalone CNN

```powershell
.\.venv\Scripts\python.exe main.py
```

[main.py](main.py) uses [cnn.py](cnn.py) and [data.py](data.py) for a separate 25-epoch CNN training run. It writes the history and best validation checkpoint under `outputs/` and leaves fold 10 unevaluated. Use the model notebooks for the 40-epoch experiments in the table.
