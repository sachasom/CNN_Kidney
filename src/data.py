"""Data preparation: cleaning, train / valid / test split and image loading.

The steps are explained in notebooks/02_preprocessing.ipynb:
  1. scan_raw                 list of the raw images (class, number, size, md5...)
  2. remove_exact_duplicates  remove identical files
  3. assign_series            group consecutive, almost identical slices into "series"
  4. group_split              split by series (a whole series goes into a single split)
  5. export_splits            data/{train,valid,test}/<class>/ + data/metadata.csv
"""
import hashlib
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

RAW_DIR = Path("archive/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone")
DATA_DIR = Path("data")
CLASSES = ["Cyst", "Normal", "Stone", "Tumor"]
SPLITS = ["train", "valid", "test"]
SERIES_THRESHOLD = 0.02  # max distance between two consecutive slices of the same series (see notebook 02)


# 1. Inventory
def scan_raw(raw_dir=None):
    """One row per image, sorted by class then by file number."""
    raw_dir = Path(raw_dir or RAW_DIR)
    rows = []
    for label, cls in enumerate(CLASSES):
        for f in (raw_dir / cls).glob("*.jpg"):
            with Image.open(f) as im:
                w, h = im.size
            rows.append({
                "path": str(f),
                "filename": f.name,
                "cls": cls,
                "label": label,
                "num": int(re.search(r"\((\d+)\)", f.name).group(1)),  # "Cyst- (12).jpg" -> 12
                "width": w,
                "height": h,
                "view": "axial" if w == h else "coronal",  # 512x512 = axial, rectangle = coronal
                "md5": hashlib.md5(f.read_bytes()).hexdigest(),
            })
    return pd.DataFrame(rows).sort_values(["label", "num"]).reset_index(drop=True)


def thumbnails(paths, size=32):
    """32x32 grayscale thumbnails with values in [0, 1], one row per image."""
    out = np.empty((len(paths), size * size), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im.draft("L", (size * 4, size * 4))  # decode the JPEG at low resolution, much faster
            out[i] = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    return out / 255.0


# 2. Exact duplicates
def remove_exact_duplicates(df):
    """Keep the first image of each md5. Returns (kept images, removed images)."""
    dup = df.duplicated("md5", keep="first")
    return df[~dup].reset_index(drop=True), df[dup].reset_index(drop=True)


# 3. Series of slices
def consecutive_distances(df, thumbs):
    """Distance between each image and the previous one of the same class (mean absolute difference).

    The first image of each class has no previous image: NaN.
    """
    d = np.full(len(df), np.nan, dtype=np.float32)
    d[1:] = np.abs(thumbs[1:] - thumbs[:-1]).mean(axis=1)
    d[(df["cls"] != df["cls"].shift()).to_numpy()] = np.nan
    return d


def assign_series(df, dist, threshold=SERIES_THRESHOLD):
    """A new series starts when: new class, different image size, or distance > threshold."""
    new_series = (
        np.isnan(dist)
        | (dist > threshold)
        | (df["width"] != df["width"].shift()).to_numpy()
        | (df["height"] != df["height"].shift()).to_numpy()
    )
    df = df.copy()
    df["series"] = [f"{c}_{i:04d}" for c, i in zip(df["cls"], np.cumsum(new_series))]
    return df


# 4. Split by series
def group_split(df, val_size=0.15, test_size=0.15, seed=42):
    """For each class, shuffle the series, fill the test set first, then validation, the rest goes to train.

    A series is never cut between two splits.
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"] = "train"
    for cls in CLASSES:
        sizes = df[df["cls"] == cls].groupby("series").size()
        series = sizes.index.to_numpy().copy()
        rng.shuffle(series)
        total, n = sizes.sum(), 0
        for s in series:
            if n < test_size * total:
                split = "test"
            elif n < (test_size + val_size) * total:
                split = "valid"
            else:
                break
            df.loc[df["series"] == s, "split"] = split
            n += sizes[s]
    return df


# 5. Export
def export_splits(df, overwrite=False):
    """Creates data/<split>/<class>/<file> (hard links, no copy) and data/metadata.csv."""
    if (DATA_DIR / "train").exists():
        if not overwrite:
            raise FileExistsError("data/train already exists (use overwrite=True to redo the split)")
        for sub in SPLITS + ["cache"]:
            shutil.rmtree(DATA_DIR / sub, ignore_errors=True)
    for row in df.itertuples():
        dst = DATA_DIR / row.split / row.cls / row.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(row.path, dst)
    df.to_csv(DATA_DIR / "metadata.csv", index=False)


def prepare_data(raw_dir=None, overwrite=False):
    """All the steps at once (same code as notebook 02). Does nothing if data/ already exists."""
    if (DATA_DIR / "train").exists() and not overwrite:
        return pd.read_csv(DATA_DIR / "metadata.csv")
    df, _ = remove_exact_duplicates(scan_raw(raw_dir))
    df = assign_series(df, consecutive_distances(df, thumbnails(df["path"])))
    df = group_split(df)
    export_splits(df, overwrite=overwrite)
    return df


# Image preprocessing
def body_bbox(gray, threshold=15, margin=0.03):
    """Box (x0, y0, x1, y1) around the patient's body.

    We keep the bright pixels, a morphological opening detaches the scanner table,
    then we take the largest connected region and add a 3 % margin.
    """
    mask = ndimage.binary_opening(gray > threshold, iterations=3)
    labels, n = ndimage.label(mask)
    if n == 0:
        return 0, 0, gray.shape[1], gray.shape[0]
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    ys, xs = np.where(labels == largest)
    h, w = gray.shape
    my, mx = int(margin * h), int(margin * w)
    return max(xs.min() - mx, 0), max(ys.min() - my, 0), min(xs.max() + mx + 1, w), min(ys.max() + my + 1, h)


def preprocess_image(path, img_size, crop=False):
    """Grayscale, optional crop, black padding to get a square, then resize.

    The padding avoids squashing the coronal slices, which are rectangular.
    """
    with Image.open(path) as im:
        im = im.convert("L")
    if crop:
        im = im.crop(body_bbox(np.asarray(im)))
    w, h = im.size
    side = max(w, h)
    square = Image.new("L", (side, side), 0)
    square.paste(im, ((side - w) // 2, (side - h) // 2))
    return np.asarray(square.resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)


def list_split_files(split):
    """[(path, label)] in the order used by load_split."""
    return [(f, label) for label, cls in enumerate(CLASSES)
            for f in sorted((DATA_DIR / split / cls).glob("*.jpg"))]


def load_split(split, img_size, crop=False):
    """Preprocessed images of a split: X (N, H, W, 1) as uint8 and y (N,) as int.

    The first call saves the result in data/cache/ so the next calls are faster.
    """
    cache = DATA_DIR / "cache" / f"{split}_{img_size}{'_crop' if crop else ''}.npz"
    if cache.exists():
        d = np.load(cache)
        X, y = d["X"], d["y"]
    else:
        files = list_split_files(split)
        X = np.stack([preprocess_image(f, img_size, crop) for f, _ in files])
        y = np.array([label for _, label in files], dtype=np.int64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, y=y)
    return X[..., np.newaxis], y  # add the channel axis (1 channel, grayscale)


def series_of(split):
    """Series name of each image of a split, in the order of load_split."""
    meta = pd.read_csv(DATA_DIR / "metadata.csv").set_index(["cls", "filename"])
    return np.array([meta.loc[(CLASSES[label], f.name), "series"] for f, label in list_split_files(split)])
