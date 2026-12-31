"""Streamlit interface for Amazon review sentiment prediction."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
DATA_PATH = ROOT / "data" / "sample_reviews.csv"

st.set_page_config(page_title="Amazon Review Sentiment Analyzer", page_icon="🛍️", layout="centered")
st.title("🛍️ Amazon Product Review Sentiment Analysis")
st.write("Enter a product review to classify its sentiment as positive or negative.")

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    from train import main
    # Train a small demo model automatically if the model file is missing.
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    data = pd.read_csv(DATA_PATH)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(data["review"], data["sentiment"])
    return model

model = load_model()
review = st.text_area("Your product review", placeholder="Example: The product is excellent and easy to use...", height=140)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        prediction = model.predict([review.strip()])[0]
        probabilities = model.predict_proba([review.strip()])[0]
        confidence = float(probabilities.max())
        if prediction == "positive":
            st.success(f"Predicted sentiment: {prediction.upper()} 😊")
        else:
            st.error(f"Predicted sentiment: {prediction.upper()} 🙁")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.caption("Confidence is the model's estimated probability, not a guarantee.")

st.divider()
st.subheader("Try sample reviews")
examples = [
    "Excellent quality and works perfectly. Great value!",
    "Stopped working after two days. Very disappointing.",
]
for example in examples:
    st.write(f"• {example}")

st.info("This repository includes a small illustrative dataset for demonstration. For meaningful real-world results, train with a larger, labelled Amazon reviews dataset.")
