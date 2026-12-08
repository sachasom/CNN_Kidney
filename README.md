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
  03_cnn_baseline.ipynb       model 1: baseline CNN + comparison with a random split and with the gray levels alone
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
Google Colab to train the models in a reasonable time. On Linux or WSL2, `pip install "tensorflow[and-cuda]"`
installs TensorFlow with CUDA (we used TensorFlow 2.22).

Download the dataset from Kaggle and unzip it in `archive/`, to get
`archive/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/{Cyst,Normal,Stone,Tumor}/`.

## Run

Run the notebooks in order. Notebook 02 creates `data/` (the split) and must be run before the models.
Notebooks 04 and 05 train a lot of models: about 3 hours for 04 and 2 hours for 05 on our GPU (RTX 5070, 12 GB,
TensorFlow in WSL2). A finished run is not trained again, so you can restart a notebook after an interruption and
it continues where it stopped.

To run them without keeping Jupyter open:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_cnn_improvements.ipynb
```

All runs use a batch of 64. ResNet50 at 192 px needs about 7 GB of GPU memory. With a smaller GPU, lower
`batch_size` in the config of the step and say it in the text. On our GPU, training many models in the same
notebook kernel crashed once with a cuDNN error: restarting the notebook was enough.

## Main results

Test set split by series, mean over 3 seeds:

| model | accuracy | macro F1 | Tumor recall |
|---|---|---|---|
| e0, baseline CNN | 0.75 | 0.63 | 0.14 |
| e6, residual CNN, crop, 192 px | 0.84 | 0.80 | 0.34 |
| ResNet50, ImageNet, frozen base | 0.53 | 0.41 | 0.31 |
| ResNet50, ImageNet, full fine-tuning | 0.92 | 0.91 | 0.84 |
| ResNet50, random weights | 0.73 | 0.70 | 0.35 |

A simple classifier that only sees the gray levels of each slice (not the shapes) already gets 0.58 macro F1
(notebook 03). Part of the class can be guessed from how the images look overall, so the scores should be
compared to this and not only to a random guess (0.25).

The details and the discussion are in the "Conclusions" cell of each notebook.

## Still to do

All the notebooks have been run with the Keras version and their conclusions use these results. Ideas we did not
have time for:

1. a cross-validation by series, because the test set only has 46 series (5 of them Tumor);
2. the vote per series and TTA for the fine-tuned ResNet50 (only done for the CNN e6 in notebook 04);
3. look at the two Stone series that every model misses (`Stone_0176` and `Stone_0177`);
4. check which part of the image the models look at (for example with Grad-CAM), to be sure they use the kidneys
   and not only the gray levels.
