"""Training and evaluation of one experiment.

An experiment is described by a dictionary (see DEFAULTS). run(config, seed) trains the model
and saves everything in results/<name>-s<seed>/:
    config.json   the config used
    history.csv   loss / accuracy / macro F1 of each epoch (train and validation)
    best.keras    the best model (best validation value of config["select"])
    test.json     the results on the test set

If the folder already exists with the same config, run() does not train again: it returns the folder.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow import keras

from src.data import CLASSES, load_split
from src.models import build_cnn, build_resnet50

RESULTS_DIR = Path("results")

DEFAULTS = {
    "name": None,
    # model
    "model": "cnn",            # "cnn" or "resnet50"
    "block": "plain",          # cnn: "plain" or "residual"
    "widths": [32, 64, 128, 256],
    "dropout": 0.3,
    "drop2d": 0.0,
    "freeze_base": False,      # resnet50: True = only the head is trained
    "pretrained": True,        # resnet50: False = random weights instead of the ImageNet weights
    "finetune_from": None,     # name of an experiment: start from its best model (same seed)
    # data
    "img_size": 128,
    "crop": False,             # crop the image around the patient's body
    "augment": "flip",         # "flip", "strong" or "none"
    "sampler": "random",       # "random" or "balanced" (same number of images from each class)
    "mixup": None,             # e.g. {"alpha": 0.4, "cutmix_prob": 0.5, "prob": 0.8}
    # training
    "epochs": 10,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "class_weights": True,     # weights inversely proportional to the class frequency in the loss
    "loss": "crossentropy",    # "crossentropy" or "focal"
    "focal_gamma": 2.0,
    "label_smoothing": 0.0,
    "select": "accuracy",      # validation metric that picks the best model: "accuracy" or "f1"
    "patience": None,          # early stopping (None = no early stopping)
    "min_epochs": 0,           # no early stopping before this epoch
}


# Training data: batches with balanced sampler and MixUp / CutMix (same idea as the
# keras.utils.Sequence of Lab 3)
class TrainBatches(keras.utils.PyDataset):
    def __init__(self, X, y, batch_size, sampler="random", mixup=None, seed=0):
        super().__init__()
        self.X, self.y = X, y
        self.batch_size, self.sampler, self.mixup = batch_size, sampler, mixup
        self.rng = np.random.default_rng(seed)
        counts = np.bincount(y, minlength=len(CLASSES))
        self.p = (1.0 / counts)[y] / len(CLASSES)  # probability to draw each image with the balanced sampler
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.X) / self.batch_size)

    def on_epoch_end(self):
        n = len(self.X)
        if self.sampler == "balanced":
            # draw with replacement: each class has the same probability
            self.order = self.rng.choice(n, size=n, replace=True, p=self.p)
        else:
            self.order = self.rng.permutation(n)

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        x = self.X[idx].astype("float32") / 255.0
        y = keras.utils.to_categorical(self.y[idx], len(CLASSES))
        if self.mixup and self.rng.random() < self.mixup.get("prob", 1.0):
            x, y = mix_batch(x, y, self.mixup.get("alpha", 0.4), self.mixup.get("cutmix_prob", 0.5), self.rng)
        return x, y


def mix_batch(x, y, alpha, cutmix_prob, rng):
    """MixUp or CutMix on a batch (one-hot labels).

    MixUp  : two images are blended, x = lam * a + (1 - lam) * b, and the same for the labels.
    CutMix : a rectangle of image b is pasted into image a; the label follows the area of each image.
    """
    lam = rng.beta(alpha, alpha)
    perm = rng.permutation(len(x))
    if rng.random() < cutmix_prob:
        h, w = x.shape[1:3]
        ch, cw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
        cy, cx = rng.integers(h), rng.integers(w)
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.copy()
        x[:, y0:y1, x0:x1] = x[perm, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    else:
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * y + (1 - lam) * y[perm]


def to_float(X):
    return X.astype("float32") / 255.0


# Model, optimizer and loss
def build_model(cfg, seed):
    if cfg["finetune_from"]:
        # start from the best model of another experiment and unfreeze the whole network
        model = keras.models.load_model(run_dir_of(cfg["finetune_from"], seed) / "best.keras", compile=False)
        for layer in model.layers:
            layer.trainable = True
        return model
    if cfg["model"] == "cnn":
        return build_cnn(cfg["img_size"], cfg["block"], cfg["widths"], cfg["dropout"], cfg["drop2d"], cfg["augment"])
    if cfg["model"] == "resnet50":
        return build_resnet50(cfg["img_size"], cfg["dropout"], cfg["augment"], cfg["freeze_base"], cfg["pretrained"])
    raise ValueError(f"unknown model: {cfg['model']}")


def lr_schedule(cfg, steps_per_epoch):
    """The learning rate goes up during the first 30 % of training, then goes down following a cosine."""
    total = cfg["epochs"] * steps_per_epoch
    warmup = int(0.3 * total)
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=cfg["lr"] / 25, warmup_target=cfg["lr"], warmup_steps=warmup,
        decay_steps=total - warmup, alpha=1e-3)


def make_loss(cfg):
    if cfg["loss"] == "focal":
        # alpha=1: no extra weighting on top of class_weight
        return keras.losses.CategoricalFocalCrossentropy(alpha=1.0, gamma=cfg["focal_gamma"],
                                                         label_smoothing=cfg["label_smoothing"])
    return keras.losses.CategoricalCrossentropy(label_smoothing=cfg["label_smoothing"])


def compile_model(model, cfg, steps_per_epoch):
    """AdamW (Adam + weight decay) with the learning rate schedule, and the metrics we follow."""
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule(cfg, steps_per_epoch),
                                         weight_decay=cfg["weight_decay"]),
        loss=make_loss(cfg),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                 keras.metrics.F1Score(average="macro", name="f1")],
    )


def class_weights_of(y):
    """Weight of each class = N / (number of classes * number of images of the class).

    A rare class (Stone) counts more in the loss, a frequent class (Normal) counts less.
    """
    counts = np.bincount(y, minlength=len(CLASSES))
    return {k: len(y) / (len(CLASSES) * c) for k, c in enumerate(counts)}


def run_dir_of(name, seed):
    return RESULTS_DIR / f"{name}-s{seed}"


# Training
def run(config, seed=42, verbose=2):
    """Trains an experiment (or reloads it if it already exists), evaluates it on the test set and returns its folder."""
    cfg = {**DEFAULTS, **config, "seed": seed}
    run_dir = run_dir_of(cfg["name"], seed)
    if (run_dir / "test.json").exists():
        old = json.loads((run_dir / "config.json").read_text())
        if old == json.loads(json.dumps(cfg)):
            print(f"already done: {run_dir}")
            return run_dir
        raise ValueError(f"{run_dir} exists with another config: delete the folder or change the name")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    keras.utils.set_random_seed(seed)

    X_tr, y_tr = load_split("train", cfg["img_size"], cfg["crop"])
    X_val, y_val = load_split("valid", cfg["img_size"], cfg["crop"])
    train_data = TrainBatches(X_tr, y_tr, cfg["batch_size"], cfg["sampler"], cfg["mixup"], seed)
    val_data = (to_float(X_val), keras.utils.to_categorical(y_val, len(CLASSES)))

    model = build_model(cfg, seed)
    compile_model(model, cfg, len(train_data))
    class_weight = class_weights_of(y_tr) if cfg["class_weights"] else None

    monitor = f"val_{cfg['select']}"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"), monitor=monitor, mode="max", save_best_only=True),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]
    if cfg["patience"]:
        callbacks.append(keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=cfg["patience"],
                                                       start_from_epoch=cfg["min_epochs"]))

    print(f"{run_dir}: {model.count_params():,} parameters")
    model.fit(train_data, validation_data=val_data, epochs=cfg["epochs"], class_weight=class_weight,
              callbacks=callbacks, verbose=verbose)
    evaluate(run_dir)
    keras.backend.clear_session()
    return run_dir


# Evaluation
def load_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())


def predict(run_dir, split="test", tta=False):
    """Predictions of the best model of a run -> (true y, predicted y, probabilities).

    tta=True: we also predict the flipped image and average the two probabilities.
    """
    cfg = load_config(run_dir)
    model = keras.models.load_model(Path(run_dir) / "best.keras", compile=False)
    X, y = load_split(split, cfg["img_size"], cfg["crop"])
    X = to_float(X)
    probs = model.predict(X, batch_size=64, verbose=0)
    if tta:
        probs = (probs + model.predict(X[:, :, ::-1], batch_size=64, verbose=0)) / 2
    return y, probs.argmax(axis=1), probs


def evaluate(run_dir, split="test"):
    """Computes the metrics on a split and writes them to <run>/<split>.json."""
    y, pred, _ = predict(run_dir, split)
    report = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    out = {
        "accuracy": float((y == pred).mean()),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "recall": {c: report[c]["recall"] for c in CLASSES},
        "precision": {c: report[c]["precision"] for c in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    (Path(run_dir) / f"{split}.json").write_text(json.dumps(out, indent=2))
    return out


def summary(run_dirs):
    """A table with one row per run: number of epochs, best validation F1 and test results."""
    rows = []
    for d in run_dirs:
        d = Path(d)
        hist = pd.read_csv(d / "history.csv")
        test = json.loads((d / "test.json").read_text())
        rows.append({
            "run": d.name,
            "epochs": len(hist),
            "val_f1": hist["val_f1"].max(),
            "test_acc": test["accuracy"],
            "test_f1": test["f1_macro"],
            **{f"recall_{c}": test["recall"][c] for c in CLASSES},
        })
    return pd.DataFrame(rows).set_index("run")
