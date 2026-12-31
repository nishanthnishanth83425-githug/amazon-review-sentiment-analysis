# Amazon Product Review Sentiment Analysis

A beginner-friendly machine learning project that classifies product review text as **positive** or **negative** using Python, Pandas, TF-IDF and Logistic Regression (Scikit-learn). A Streamlit web app provides an interactive prediction interface.

## Project workflow

1. Load labelled review text from a CSV file.
2. Remove empty rows and normalize text/labels.
3. Convert text into numerical TF-IDF features (unigrams and bigrams).
4. Split the dataset into training and testing sets.
5. Train a Logistic Regression classifier.
6. Evaluate with accuracy, precision, recall, F1-score and a confusion matrix.
7. Save the trained model and predict sentiment for new reviews.

## Repository structure

```text
amazon-review-sentiment/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── sample_reviews.csv
└── models/
    └── sentiment_model.joblib   # created after training
```

## Setup

Python 3.9 or newer is recommended.

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Train and evaluate

```bash
python train.py
```

The script prints accuracy, a classification report and a confusion matrix. It saves the model to `models/sentiment_model.joblib`.

### Use your own Amazon reviews dataset

Prepare a CSV with two columns: `review` and `sentiment`. Sentiment labels should be `positive` or `negative` (or another consistent pair of labels).

```bash
python train.py --data path/to/your_reviews.csv
```

For different column names:

```bash
python train.py --data path/to/reviews.csv --text-col review_text --label-col label
```

## Run the web application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`) and enter a review.

## Dataset note

`data/sample_reviews.csv` is a small, illustrative dataset created for this demo so the project can run immediately. It is **not** an official Amazon dataset and is too small to support reliable real-world conclusions. For a portfolio-quality experiment, use a properly licensed, larger labelled dataset, document its source, and compare performance on a held-out test set.

## Evaluation

Accuracy and F1-score are printed during training. Because the bundled dataset is small and illustrative, the resulting metrics are only a software demonstration and should not be presented as benchmark results.

## Tools and technologies

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Joblib

## Future improvements

- Train on a larger, balanced, real-world review dataset.
- Add neutral sentiment and multiclass classification.
- Compare Logistic Regression, Naive Bayes and Linear SVM.
- Add cross-validation and hyperparameter tuning.
- Add confusion-matrix visualization and model versioning.

## License

Add a license file if you intend to publish this repository for reuse. Check the dataset's licence and terms before redistributing any external data.
