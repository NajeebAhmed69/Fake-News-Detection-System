
import argparse

from lime.lime_text import LimeTextExplainer

import config
from data_utils import clean_text
from predict import FakeNewsPredictor


def explain_text(predictor: FakeNewsPredictor, text: str, num_features: int = 10,
                 num_samples: int = 500):
    """Return a LIME Explanation object (use .as_list() or .as_html())."""
    explainer = LimeTextExplainer(class_names=["real", "fake"], random_state=config.SEED)
    return explainer.explain_instance(clean_text(text), predictor.predict_proba,
                                      num_features=num_features, num_samples=num_samples,
                                      labels=(1,))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--backend", default="transformer", choices=["baseline", "transformer"])
    ap.add_argument("--samples", type=int, default=500)
    a = ap.parse_args()
    exp = explain_text(FakeNewsPredictor(a.backend), a.text, num_samples=a.samples)
    print("Word weights (positive = pushes towards FAKE):")
    for word, weight in exp.as_list(label=1):
        print(f"  {word:20s} {weight:+.3f}")
    out = config.RESULTS_DIR / "lime_explanation.html"
    exp.save_to_file(str(out))
    print("Saved", out)
