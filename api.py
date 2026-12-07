
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import FakeNewsPredictor

app = FastAPI(title="Fake News Detection API", version="1.0")
_cache: dict = {}


class Item(BaseModel):
    text: str
    backend: str = "transformer"   # or "baseline"


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Item):
    if len(item.text.split()) < 15:
        raise HTTPException(status_code=422, detail="Text must contain at least 15 words.")
    if item.backend not in ("transformer", "baseline"):
        raise HTTPException(status_code=422, detail="backend must be 'transformer' or 'baseline'.")
    if item.backend not in _cache:
        try:
            _cache[item.backend] = FakeNewsPredictor(item.backend)
        except Exception as e:  # model files missing, etc.
            raise HTTPException(status_code=503, detail=f"Could not load model: {e}")
    return _cache[item.backend].predict(item.text)
