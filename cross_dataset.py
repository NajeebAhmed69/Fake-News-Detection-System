
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import config
from data_utils import (compute_metrics, load_isot, load_liar, log_result,
                        save_confusion_matrix, split_data)


def score(proba_fn, df):
    p_fake = proba_fn(df["text"].tolist())[:, 1]
    pred = (p_fake >= 0.5).astype(int)
    return pred, compute_metrics(df["label"], pred, p_fake)


def main():
    isot = load_isot()
    _, _, isot_test = split_data(isot)
    liar_all = load_liar()
    liar_train = load_liar(("train", "valid"))
    liar_test = load_liar(("test",))
    print(f"ISOT test {len(isot_test)} | LIAR all {len(liar_all)} | LIAR train+valid {len(liar_train)} | LIAR test {len(liar_test)}")

    # --- A and C: a fresh TF-IDF + LogReg trained on LIAR -----------------------------------
    liar_model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"))
    liar_model.fit(liar_train["text"], liar_train["label"])

    _, m = score(liar_model.predict_proba, liar_test)
    log_result("liar_in_domain", "tfidf_logreg", "liar_train", "liar_test", m)

    pred, m = score(liar_model.predict_proba, isot_test)
    log_result("liar_to_isot", "tfidf_logreg", "liar_train", "isot_test", m)
    save_confusion_matrix(isot_test["label"], pred, "LIAR -> ISOT (logreg)",
                          config.RESULTS_DIR / "cm_liar_to_isot.png")

    # --- B: ISOT-trained models on LIAR 
    base_path = config.MODELS_DIR / "baseline.joblib"
    if base_path.exists():
        base = joblib.load(base_path)
        pred, m = score(base.predict_proba, liar_all)
        log_result("isot_to_liar", "baseline_best", "isot_train", "liar_all", m)
        save_confusion_matrix(liar_all["label"], pred, "ISOT -> LIAR (baseline)",
                              config.RESULTS_DIR / "cm_isot_to_liar_baseline.png")
    else:
        print("models/baseline.joblib not found: run train_baseline.py first")

    if (config.MODELS_DIR / "transformer").exists():
        from predict import FakeNewsPredictor
        tf = FakeNewsPredictor("transformer")
        pred, m = score(tf.predict_proba, liar_all)
        log_result("isot_to_liar", "transformer", "isot_train", "liar_all", m)
        save_confusion_matrix(liar_all["label"], pred, "ISOT -> LIAR (transformer)",
                              config.RESULTS_DIR / "cm_isot_to_liar_transformer.png")
    else:
        print("models/transformer not found: skipping transformer rows")

    print("\nAll rows are saved in results/results.csv")


if __name__ == "__main__":
    main()
