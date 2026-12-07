# 📰 Fake News Detection System

A final year project (FYP) that classifies English news text as **real** or **fake**. It compares classical machine learning baselines (TF-IDF) with a fine-tuned **DistilBERT** transformer, tests how well the models generalize across datasets, explains predictions with **LIME**, and ships with a **Streamlit** web interface and a **FastAPI** service.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)

> ⚠️ **The system estimates a probability from writing patterns. It does not verify facts.** Use it as a warning signal, never as a final judgement.

---

## Table of contents
- [Features](#features)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Datasets](#datasets)
- [Quick start](#quick-start)
- [Training on Google Colab (no GPU needed)](#training-on-google-colab-no-gpu-needed)
- [Running the web app](#running-the-web-app)
- [Using the API and command line](#using-the-api-and-command-line)
- [Evaluation methodology](#evaluation-methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)
- [Author](#author)

---

## Features
- **Three baseline models:** TF-IDF with Logistic Regression, Linear SVM, and Complement Naive Bayes.
- **Transformer model:** fine-tuned DistilBERT (easy to swap for RoBERTa in `config.py`).
- **Leakage-aware cleaning:** removes source fingerprints such as `(Reuters)` datelines that let models "cheat".
- **Cross-dataset evaluation:** train on ISOT, test on LIAR (and the reverse) to measure real-world generalization.
- **Explainability:** LIME highlights the words that pushed a prediction towards fake or real.
- **Streamlit app:** paste text, see the probability, confidence warning, LIME explanation, and session history.
- **REST API:** FastAPI endpoint for integrating the model elsewhere.
- **Reproducible:** fixed seeds, one `config.py`, results logged to `results/results.csv`.

## How it works

```mermaid
flowchart LR
    A[Raw news text] --> B[Clean text<br/>remove URLs, HTML, source tags]
    B --> C1[TF-IDF + classical ML]
    B --> C2[DistilBERT fine-tuned]
    C1 --> D[Probability fake / real]
    C2 --> D
    D --> E[Streamlit app / API / CLI]
    D --> F[LIME word explanation]
```

## Project structure

```
fake-news-detector/
├── config.py                  # paths, model name, max length, seed
├── data_utils.py              # loading, cleaning, splitting, metrics
├── train_baseline.py          # TF-IDF + LogReg / SVM / Naive Bayes
├── train_transformer.py       # fine-tune DistilBERT (GPU recommended)
├── cross_dataset.py           # ISOT <-> LIAR generalization tests
├── predict.py                 # predictor class used by app, API, CLI, LIME
├── explain.py                 # LIME explanations
├── streamlit_app_english.py   # full web interface (recommended)
├── app.py                     # simpler Streamlit version
├── api.py                     # FastAPI service
├── English_Fake_News_Detection_Colab.ipynb   # run everything on free Colab GPU
├── requirements.txt
├── .gitignore
├── data/
│   ├── isot/                  # put Fake.csv and True.csv here (not included)
│   └── liar/                  # put train.tsv, valid.tsv, test.tsv here (not included)
├── models/                    # trained models are saved here (not included)
└── results/                   # metrics table, confusion matrices, top features
```

## Datasets
Datasets are **not included** in this repository. Download them and place them as shown above.

| Dataset | Type | Used for |
|---|---|---|
| **ISOT / Kaggle "Fake and Real News"** | Full news articles (`Fake.csv`, `True.csv`) | Main training and in-domain testing |
| **LIAR** | Short political statements (`train/valid/test.tsv`) | Cross-dataset generalization test |

Notes:
- For ISOT, only the title and text are used. The `subject` and `date` columns are dropped on purpose because they leak the label.
- LIAR's six labels are collapsed to binary: *true, mostly-true, half-true* = real; *barely-true, false, pants-fire* = fake.
- Label convention everywhere: **0 = real, 1 = fake**.
- Check each dataset's license and cite the original papers (see [References](#references)).

## Quick start

**Requirements:** Python 3.10 or newer.

```bash
# 1. Clone
git clone https://github.com/NajeebAhmed69/fake-news-detector.git
cd fake-news-detector

# 2. Create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies (PyTorch is large, this takes a few minutes)
pip install -r requirements.txt
```

Then add the datasets (see above) and train the baselines on CPU:

```bash
python train_baseline.py
```

## Training on Google Colab (no GPU needed)

The transformer needs a GPU, so train it on Colab's free T4:

1. Open [colab.research.google.com](https://colab.research.google.com) and upload `English_Fake_News_Detection_Colab.ipynb`.
2. **Runtime > Change runtime type > T4 GPU > Save.**
3. Run the cells top to bottom. The notebook creates the project files, asks you to upload `Fake.csv` and `True.csv`, trains the baselines and DistilBERT, shows the results, and lets you test your own text.
4. Save the trained model to Google Drive or download it (the notebook shows how).
5. Place the downloaded folder at `models/transformer/` in your local copy. It must contain `config.json`, `model.safetensors`, and the tokenizer files directly inside.

Quick test of training (about 3 minutes): `python train_transformer.py --sample 2000 --epochs 1`

Full training (about 20 to 40 minutes on a T4): `python train_transformer.py --epochs 2`

## Running the web app

```bash
streamlit run streamlit_app_english.py
```

The app opens at `http://localhost:8501`. Paste an article (at least 15 words), click **Check**, and optionally enable **Explain prediction (LIME)**. LIME is slow on CPU, so use it for selected examples.


## Using the API and command line

**Command line**

```bash
python predict.py "Paste a full news article here ..." --backend transformer
python explain.py "Paste a full news article here ..." --backend baseline
```

**REST API**

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive documentation. Send a `POST` request to `/predict`:

```json
{ "text": "Paste a full news article here ...", "backend": "transformer" }
```

Example response:

```json
{ "label": "real", "confidence": 0.93, "p_real": 0.93, "p_fake": 0.07 }
```

## Evaluation methodology

1. **Cleaning before splitting:** URLs, HTML, image credits, and source tags are removed, then exact duplicates are dropped. ISOT real articles begin with `CITY (Reuters) -`, which would otherwise let a model reach very high accuracy by detecting the source instead of the content.
2. **Stratified split:** 70% train, 15% validation, 15% test, with a fixed random seed.
3. **Metrics:** accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
4. **Cross-dataset tests** (`cross_dataset.py`):
   - LIAR in-domain (train and test on LIAR)
   - ISOT to LIAR (train on ISOT, test on unseen LIAR)
   - LIAR to ISOT (train on LIAR, test on ISOT)
5. **Error analysis:** `results/top_features.txt` lists the words each class relies on, so remaining shortcuts can be spotted.


## Limitations
- The model detects **writing patterns**, not factual correctness. Well-written fake news can be marked real, and unusual real news can be marked fake.
- Training data is mostly US political news, so other topics, regions, and very short claims may perform worse.
- ISOT-style datasets are known to contain source artifacts; high in-domain accuracy does not guarantee real-world accuracy.
- Output is a probability and should be combined with human judgement and fact-checking.


## References
- Ahmed, H., Traore, I., Saad, S. (2017). *Detection of Online Fake News Using N-Gram Analysis and Machine Learning Techniques.* (ISOT dataset)
- Wang, W. Y. (2017). *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection.* ACL. (LIAR dataset)
- Sanh, V., Debut, L., Chaumond, J., Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.*
- Ribeiro, M. T., Singh, S., Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* (LIME)

## Author

**Najeeb Ahmed**

- GitHub: [NajeebAhmed69](https://github.com/NajeebAhmed69)
- LinkedIn: [najeeb-ahmed](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
- Email: [najeebahmd69@gmail.com](mailto:najeebahmd69@gmail.com)

Feedback, issues, and suggestions are welcome.

## Disclaimer
This project was built for educational and research purposes as a final year project. It is not a substitute for professional fact-checking.
