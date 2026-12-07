"""Step 1: classical ML baselines (TF-IDF + LogReg / SVM / Naive Bayes) on ISOT.

Run:  python train_baseline.py
Outputs: models/baseline.joblib, results/results.csv, confusion matrix PNGs.
"""
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

import config
from data_utils import (compute_metrics, load_isot, log_result,
                        save_confusion_matrix, split_data)


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                           sublinear_tf=True, max_features=200_000)


def build_models() -> dict:
    return {
        "logreg": make_pipeline(tfidf(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "linear_svm": make_pipeline(
            tfidf(), CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)),
        "complement_nb": make_pipeline(tfidf(), ComplementNB()),
    }


def evaluate(model, df):
    prob_fake = model.predict_proba(df["text"])[:, 1]
    pred = (prob_fake >= 0.5).astype(int)
    return pred, compute_metrics(df["label"], pred, prob_fake)


def main():
    df = load_isot()
    train, val, test = split_data(df)
    print(f"ISOT after cleaning: {len(df)} rows | train {len(train)} val {len(val)} test {len(test)}")
    print("Fake share:", round(df["label"].mean(), 3))

    best_name, best_f1, best_model = None, -1.0, None
    for name, model in build_models().items():
        print(f"\nTraining {name} ...")
        model.fit(train["text"], train["label"])
        _, val_m = evaluate(model, val)
        pred, test_m = evaluate(model, test)
        log_result("in_domain", name, "isot_train", "isot_val", val_m)
        log_result("in_domain", name, "isot_train", "isot_test", test_m)
        save_confusion_matrix(test["label"], pred, f"{name} (ISOT test)",
                              config.RESULTS_DIR / f"cm_baseline_{name}.png")
        if val_m["f1"] > best_f1:
            best_name, best_f1, best_model = name, val_m["f1"], model

    print(f"\nBest baseline by validation F1: {best_name} ({best_f1})")
    joblib.dump(best_model, config.MODELS_DIR / "baseline.joblib")

    # Which words does the logistic regression rely on? (useful for error analysis)
    lr = build_models()["logreg"].fit(train["text"], train["label"])
    vec, clf = lr.steps[0][1], lr.steps[-1][1]
    vocab = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    with open(config.RESULTS_DIR / "top_features.txt", "w") as f:
        f.write("Top REAL indicators:\n" + ", ".join(vocab[order[:30]]) + "\n\n")
        f.write("Top FAKE indicators:\n" + ", ".join(vocab[order[-30:]]) + "\n")
    print("Saved top features to results/top_features.txt (check them for source leakage!)")


if __name__ == "__main__":
    main()
