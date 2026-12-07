# Kidney CT scan classification with CNNs

Deep Learning project (ESILV A4): classify abdominal CT slices into 4 classes (normal kidney, cyst, stone, tumor)
with a CNN trained from scratch, then with transfer learning.

Dataset: [CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)
(12,446 images).

## Structure

```
notebooks/
  01_EDA.ipynb                data exploration
  02_preprocessing.ipynb      duplicates, series of slices, train / validation / test split by series
  03_cnn_baseline.ipynb       model 1: baseline CNN + comparison with a random split
  04_cnn_improvements.ipynb   improvements of the CNN from scratch (ablation study, 3 seeds)
  05_transfer_learning.ipynb  model 2: pre-trained ResNet50 (frozen base, fine-tuning, two steps)
  06_comparison.ipynb         comparison of all the runs
src/
  data.py       cleaning, split, image preprocessing
  models.py     Keras models (plain / residual CNN, ResNet50) and augmentation
  training.py   training (model.fit + callbacks) and evaluation of one experiment
  plots.py      plots
results/        one folder per run: config.json, history.csv, test.json (and best.keras, not in git)
```

## Install

```
pip install -r requirements.txt
```

You need TensorFlow 2.16 or newer (Keras 3). On Windows, TensorFlow does not use the GPU: use WSL2, Linux or
Google Colab to train the models in a reasonable time.

Download the dataset from Kaggle and unzip it in `archive/`, to get
`archive/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/{Cyst,Normal,Stone,Tumor}/`.

## Run

Run the notebooks in order. Notebook 02 creates `data/` (the split) and must be run before the models.
Notebooks 04 and 05 train a lot of models (several hours on a small GPU). A finished run is not trained again,
so you can restart them after an interruption.

To run them without keeping Jupyter open:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_cnn_improvements.ipynb
```

## Still to do

Notebooks 01, 02 and 03 have been run. Notebooks 04 and 05 have not been run with this Keras version yet (too
slow on a laptop CPU). For now, their conclusions use the results of the first version of the project (PyTorch).
To do on the desktop PC:

1. run `04_cnn_improvements.ipynb` (8 steps x 3 seeds), then update the table and the text of the
   "Conclusions" cell with the new numbers;
2. run `05_transfer_learning.ipynb`, then write its "Conclusions" cell (the questions to answer are already there);
3. run `06_comparison.ipynb` and update its conclusion.

With the GTX 1650 (4 GB), if you get an out-of-memory error, lower `batch_size` in the config of the step
(for example 32 to 16 for e6, 16 to 8 for ResNet50) and say it in the text.
