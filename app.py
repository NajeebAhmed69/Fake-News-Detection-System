
import streamlit as st
import streamlit.components.v1 as components

import config
from predict import FakeNewsPredictor

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


@st.cache_resource(show_spinner="Loading model ...")
def get_predictor(backend: str) -> FakeNewsPredictor:
    return FakeNewsPredictor(backend)


available = []
if (config.MODELS_DIR / "transformer").exists():
    available.append("transformer")
if (config.MODELS_DIR / "baseline.joblib").exists():
    available.append("baseline")

st.title("📰 Fake News Detector")
st.caption("Paste a news article or claim (English). The result is a probability, not proof.")

if not available:
    st.error("No trained model found. Run train_baseline.py and/or train_transformer.py first.")
    st.stop()

backend = st.sidebar.selectbox("Model", available,
                               help="transformer = fine-tuned DistilBERT, baseline = TF-IDF + ML")
show_explanation = st.sidebar.checkbox("Explain with LIME (slower)", value=False)
st.sidebar.info("Trained mainly on US political news (ISOT). It may be unreliable on other "
                "topics, regions, or very short claims.")

text = st.text_area("News text", height=250, placeholder="Paste the article here ...")

if st.button("Check", type="primary"):
    if len(text.split()) < 15:
        st.warning("Please paste at least 15 words so the model has something to analyse.")
    else:
        predictor = get_predictor(backend)
        res = predictor.predict(text)
        if res["label"] == "fake":
            st.error(f"Likely FAKE  ({res['p_fake']:.0%})")
        else:
            st.success(f"Likely REAL  ({res['p_real']:.0%})")
        st.progress(res["p_fake"], text=f"Fake probability: {res['p_fake']:.0%}")

        if show_explanation:
            from explain import explain_text
            with st.spinner("Computing explanation (this takes a while on CPU) ..."):
                exp = explain_text(predictor, text, num_samples=300)
            st.subheader("Words that influenced the prediction")
            st.caption("Orange/positive = pushes towards FAKE, blue/negative = towards REAL")
            components.html(exp.as_html(labels=(1,)), height=420, scrolling=True)

        st.info("Always verify important news with trusted sources or a fact-checking site.")
