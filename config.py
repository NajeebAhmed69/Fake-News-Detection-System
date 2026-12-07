from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ISOT_DIR = DATA_DIR / "isot"      # put Fake.csv and True.csv here
LIAR_DIR = DATA_DIR / "liar"      # put train.tsv, valid.tsv, test.tsv here
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
LABELS = {0: "real", 1: "fake"}   # label convention used everywhere: 0 = real, 1 = fake

TRANSFORMER_NAME = "distilbert-base-uncased"   # or "roberta-base" (slower, often better)
MAX_LEN = 256                                  # tokens per article fed to the transformer
MIN_WORDS = 10                                 # drop very short articles after cleaning

for d in (DATA_DIR, ISOT_DIR, LIAR_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
