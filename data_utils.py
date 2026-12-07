import re

import matplotlib
matplotlib.use("Agg")  # no display needed (works on servers and Colab)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split

import config

# 
# Text cleaning
# 
# ISOT real articles come from Reuters and start with e.g. "WASHINGTON (Reuters) -".
# If we leave this in, a model can score ~99% just by spotting "Reuters".
# We remove such source "fingerprints" so the model must learn from content/style.
DATELINE_RE = re.compile(r"^\s*[A-Z][A-Za-z\.\s,/'-]{1,40}\((?:Reuters|AP|AFP)\)\s*[-\u2013\u2014:]*\s*")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+)", re.I)
HTML_RE = re.compile(r"<[^>]+>")
ARTIFACT_RES = [
    re.compile(r"featured image (via|by)[^.]*\.?", re.I),
    re.compile(r"\bimage via [^.]*\.?", re.I),
    re.compile(r"\bphoto by [^.]*\.?", re.I),
    re.compile(r"getty images", re.I),
    re.compile(r"21st century wire says", re.I),
    re.compile(r"\breuters\b", re.I),
]
NON_TEXT_RE = re.compile(r"[^\w\s.,!?'\"%$-]")
SPACE_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Clean one article/statement. Used for training AND for predictions."""
    text = str(text)
    text = DATELINE_RE.sub("", text, count=1)
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    for pattern in ARTIFACT_RES:
        text = pattern.sub(" ", text)
    text = NON_TEXT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip().lower()


def _finalize(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    """Drop short rows and exact duplicates (duplicates cause train/test leakage)."""
    df = df[df["text"].str.split().str.len() >= min_words]
    df = df.drop_duplicates(subset="text")
    return df.reset_index(drop=True)


# 
# Dataset loaders (all return columns: text, label, source ; 0 = real, 1 = fake)
# 
def load_isot(min_words: int = config.MIN_WORDS) -> pd.DataFrame:
  
    fake_path, true_path = config.ISOT_DIR / "Fake.csv", config.ISOT_DIR / "True.csv"
    if not fake_path.exists() or not true_path.exists():
        raise FileNotFoundError(f"Put Fake.csv and True.csv in {config.ISOT_DIR}")
    fake, true = pd.read_csv(fake_path), pd.read_csv(true_path)
    fake["label"], true["label"] = 1, 0
    raw = pd.concat([fake, true], ignore_index=True)
    out = pd.DataFrame({
        "text": (raw["title"].fillna("") + ". " + raw["text"].fillna("")).map(clean_text),
        "label": raw["label"].astype(int),
        "source": "isot",
    })
    return _finalize(out, min_words)


LIAR_COLS = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
             "barely_true", "false", "half_true", "mostly_true", "pants_fire", "context"]
LIAR_MAP = {"true": 0, "mostly-true": 0, "half-true": 0,
            "barely-true": 1, "false": 1, "pants-fire": 1}


def load_liar(splits=("train", "valid", "test"), min_words: int = 3) -> pd.DataFrame:
    """LIAR (short political statements): data/liar/train.tsv, valid.tsv, test.tsv.
    6 labels are collapsed to binary (true/mostly-true/half-true = real)."""
    frames = []
    for s in splits:
        path = config.LIAR_DIR / f"{s}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        frames.append(pd.read_csv(path, sep="\t", header=None, names=LIAR_COLS, quoting=3))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["label"].isin(LIAR_MAP)]
    out = pd.DataFrame({
        "text": raw["statement"].map(clean_text),
        "label": raw["label"].map(LIAR_MAP).astype(int),
        "source": "liar",
    })
    return _finalize(out, min_words)


def split_data(df: pd.DataFrame, seed: int = config.SEED):
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# 
# Metrics and reporting
# 
def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    m = {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1}
    if y_score is not None and len(set(np.asarray(y_true).tolist())) > 1:
        m["roc_auc"] = roc_auc_score(y_true, y_score)
    return {k: round(float(v), 4) for k, v in m.items()}


def save_confusion_matrix(y_true, y_pred, title: str, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["real", "fake"])
    ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def log_result(experiment: str, model: str, train_on: str, test_on: str, metrics: dict):
    """Append one row to results/results.csv (your final comparison table)."""
    row = {"experiment": experiment, "model": model, "train_on": train_on,
           "test_on": test_on, **metrics}
    path = config.RESULTS_DIR / "results.csv"
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"[{experiment}] {model}: train={train_on} test={test_on} -> {metrics}")
