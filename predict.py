
import argparse

import joblib
import numpy as np

import config
from data_utils import clean_text


class FakeNewsPredictor:
    """backend='baseline'    -> models/baseline.joblib   (TF-IDF + classical ML)
       backend='transformer' -> models/transformer/      (fine-tuned DistilBERT)"""

    def __init__(self, backend: str = "transformer", max_len: int = config.MAX_LEN):
        self.backend, self.max_len = backend, max_len
        if backend == "baseline":
            self.model = joblib.load(config.MODELS_DIR / "baseline.joblib")
        elif backend == "transformer":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            path = config.MODELS_DIR / "transformer"
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        else:
            raise ValueError("backend must be 'baseline' or 'transformer'")

    def predict_proba(self, texts, batch_size: int = 16) -> np.ndarray:
        """Return array of shape (n, 2): columns = [P(real), P(fake)]."""
        texts = [clean_text(t) for t in texts]
        if self.backend == "baseline":
            return self.model.predict_proba(texts)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(out)

    def predict(self, text: str) -> dict:
        p_real, p_fake = self.predict_proba([text])[0]
        label = "fake" if p_fake >= 0.5 else "real"
        return {"label": label, "confidence": float(max(p_real, p_fake)),
                "p_real": float(p_real), "p_fake": float(p_fake)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--backend", default="transformer", choices=["baseline", "transformer"])
    a = ap.parse_args()
    print(FakeNewsPredictor(a.backend).predict(a.text))
