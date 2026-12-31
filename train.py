"""Train an Amazon review sentiment classifier."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "sample_reviews.csv"
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="CSV with review and sentiment columns")
    parser.add_argument("--text-col", default="review")
    parser.add_argument("--label-col", default="sentiment")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    required = {args.text_col, args.label_col}
    if not required.issubset(data.columns):
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
    data = data[[args.text_col, args.label_col]].dropna()
    data[args.text_col] = data[args.text_col].astype(str).str.strip()
    data[args.label_col] = data[args.label_col].astype(str).str.strip().str.lower()
    data = data[data[args.text_col] != ""]
    if data[args.label_col].nunique() < 2:
        raise ValueError("At least two sentiment classes are required.")

    stratify = data[args.label_col] if data[args.label_col].value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        data[args.text_col], data[args.label_col],
        test_size=0.2, random_state=42, stratify=stratify
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=20000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:\n", classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
