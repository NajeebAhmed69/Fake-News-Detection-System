
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from predict import FakeNewsPredictor

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Made-up demo texts (not real news) so you can test quickly during your demo.
EXAMPLES = {
    "Calm report style": (
        "The city council voted on Tuesday to approve a budget for the next fiscal year, "
        "allocating additional funds to road maintenance and public libraries. Council members "
        "said the plan was reviewed by a finance committee over several weeks. A spokesperson "
        "for the mayor's office said the budget would take effect on the first of next month "
        "and that residents could read the full document on the council's website."
    ),
    "Sensational style": (
        "SHOCKING!!! You won't BELIEVE what they are hiding from you! Insiders have leaked the "
        "TRUTH about the secret plan that the mainstream media refuses to show. Share this "
        "before it gets DELETED! Everything they told you was a lie and the powerful elites "
        "are terrified that this video is going viral right now!!!"
    ),
}


@st.cache_resource(show_spinner="Loading model (first time only) ...")
def get_predictor(backend: str) -> FakeNewsPredictor:
    return FakeNewsPredictor(backend)


def available_backends() -> list:
    found = []
    if (config.MODELS_DIR / "transformer").exists():
        found.append("transformer")
    if (config.MODELS_DIR / "baseline.joblib").exists():
        found.append("baseline")
    return found


def load_example(name: str):
    st.session_state["news_text"] = EXAMPLES[name]


st.session_state.setdefault("history", [])

# ------------------------------------------------------------------ header
st.title("📰 Fake News Detector")
st.caption("Paste an English news article or claim. The result is a probability based on "
           "writing patterns, not proof that something is true or false.")

backends = available_backends()
if not backends:
    st.error("No trained model found. Copy the folder `transformer` into `models/` "
             "(so you have `models/transformer/config.json`) and restart the app.")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    backend = st.selectbox("Model", backends,
                           help="transformer = fine-tuned DistilBERT (more accurate). "
                                "baseline = TF-IDF + classical ML (faster).")
    show_explanation = st.checkbox("Explain prediction (LIME)", value=False,
                                   help="Highlights the words that influenced the result. "
                                        "Slower on CPU (can take about a minute).")
    st.divider()
    st.subheader("Try an example")
    for name in EXAMPLES:
        st.button(name, on_click=load_example, args=(name,), use_container_width=True)
    st.divider()
    st.warning("Trained mainly on US political news (ISOT dataset). It can be unreliable "
               "for other topics, regions, or very short claims.")

tab_check, tab_about = st.tabs(["Check news", "About this system"])

# ------------------------------------------------------------------ main tab
with tab_check:
    text = st.text_area("News text", height=260, key="news_text",
                        placeholder="Paste the article here (at least 15 words) ...")
    n_words = len(text.split())
    c_btn, c_info = st.columns([1, 4])
    check = c_btn.button("Check", type="primary")
    c_info.caption(f"{n_words} words")

    if check:
        if n_words < 15:
            st.warning("Please paste at least 15 words so the model has enough to analyse.")
        else:
            predictor = get_predictor(backend)
            with st.spinner("Analysing ..."):
                res = predictor.predict(text)

            if res["label"] == "fake":
                st.error(f"Likely FAKE  ({res['p_fake']:.0%} confidence)")
            else:
                st.success(f"Likely REAL  ({res['p_real']:.0%} confidence)")

            m1, m2, m3 = st.columns(3)
            m1.metric("Fake probability", f"{res['p_fake']:.0%}")
            m2.metric("Real probability", f"{res['p_real']:.0%}")
            m3.metric("Model", backend)
            st.progress(float(res["p_fake"]), text="Fake probability")

            if res["confidence"] < 0.65:
                st.warning("The model is not confident about this text. Treat the result with caution.")

            if show_explanation:
                try:
                    from explain import explain_text
                    with st.spinner("Computing explanation (this can take a while on CPU) ..."):
                        exp = explain_text(predictor, text, num_samples=300)
                    st.subheader("Words that influenced the prediction")
                    st.caption("Positive / orange = pushes towards FAKE, negative / blue = towards REAL")
                    components.html(exp.as_html(labels=(1,)), height=420, scrolling=True)
                except ImportError:
                    st.error("LIME is not installed. Run: pip install lime")

            st.info("Always verify important news with trusted sources or a fact-checking website.")

            st.session_state["history"].append({
                "text": (text[:80] + "...") if len(text) > 80 else text,
                "verdict": res["label"],
                "fake_prob": round(res["p_fake"], 3),
                "model": backend,
            })

    if st.session_state["history"]:
        with st.expander(f"History of this session ({len(st.session_state['history'])})"):
            hist = pd.DataFrame(st.session_state["history"])
            st.dataframe(hist, use_container_width=True)
            st.download_button("Download history (CSV)", hist.to_csv(index=False),
                               file_name="fake_news_history.csv", mime="text/csv")

# ------------------------------------------------------------------ about tab
with tab_about:
    st.subheader("How it works")
    st.markdown(
        "1. Your text is cleaned (URLs, HTML and source tags removed).\n"
        "2. A fine-tuned DistilBERT model (or a TF-IDF baseline) estimates the probability that "
        "the text resembles the fake news it was trained on.\n"
        "3. Optionally, LIME shows which words pushed the prediction up or down."
    )
    st.subheader("Limitations")
    st.markdown(
        "- It does **not** check facts; it looks at writing patterns.\n"
        "- Well-written fake news can be marked real, and unusual real news can be marked fake.\n"
        "- Training data is mostly US political news, so other topics may perform worse.\n"
        "- Use it as a warning signal, not as a final judgement."
    )
