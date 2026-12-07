"""Run with: streamlit run app.py"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_email


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Fake Email Detector", page_icon="✉️", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load the fitted objects once per Streamlit server process."""
    return joblib.load(ROOT / "model.pkl"), joblib.load(ROOT / "vectorizer.pkl")


try:
    model, vectorizer = load_artifacts()
    results = pd.read_csv(ROOT / "model_results.csv")
except (FileNotFoundError, ImportError) as error:
    st.error(f"Project files are missing: {error}. Run the notebook from top to bottom first.")
    st.stop()

best_row = results.sort_values("F1", ascending=False).iloc[0]
st.title("Fake Email Detector")
st.caption("A college project that classifies email text using TF-IDF and supervised learning.")

with st.sidebar:
    st.header("Project information")
    st.write("Dataset: Spam Mails Dataset (Enron email collection)")
    st.write(f"Best model: {best_row['Model']}")
    st.metric("Test accuracy", f"{best_row['Accuracy']:.1%}")
    st.metric("Test F1-score", f"{best_row['F1']:.1%}")
    st.caption("Scores come from one held-out test split, not from the email currently entered.")

detect_tab, compare_tab, about_tab = st.tabs(["Detect", "Model Comparison", "About"])

SAMPLES = {
    "Spam offer": "Subject: Free prize! You won a cash reward. Claim your prize today!",
    "Phishing style": "Subject: Account alert. Verify your bank account immediately at https://example.com/login",
    "Normal email": "Subject: Meeting tomorrow. Hi team, our project meeting is at 10 am tomorrow. Thanks, Alex.",
}

with detect_tab:
    selected = st.selectbox("Try a sample", ["Choose a sample"] + list(SAMPLES))
    if st.button("Try sample") and selected in SAMPLES:
        st.session_state.email_text = SAMPLES[selected]
    email_text = st.text_area("Paste an email, including its subject if available", key="email_text", height=220)
    if st.button("Check Email", type="primary"):
        if not email_text.strip():
            st.warning("Please paste an email before checking it.")
        else:
            cleaned = clean_email(email_text)
            if not cleaned:
                st.warning("Please enter an email containing some words.")
            else:
                features = vectorizer.transform([cleaned])
                prediction = int(model.predict(features)[0])
                probabilities = model.predict_proba(features)[0]
                confidence = float(probabilities[prediction])
                if prediction == 1:
                    st.error(f"Fake / Spam Email — confidence {confidence:.1%}")
                else:
                    st.success(f"Legitimate Email — confidence {confidence:.1%}")
                st.caption("Confidence is the model's estimated probability, not a safety guarantee. Never rely on this result alone for security decisions.")

with compare_tab:
    st.subheader("Held-out model comparison")
    st.dataframe(results.style.format({column: "{:.1%}" for column in ["Accuracy", "Precision", "Recall", "F1"]}), hide_index=True)
    st.bar_chart(results.set_index("Model")[["Accuracy", "F1"]])

with about_tab:
    st.subheader("How it works")
    st.write("The app removes URLs, HTML, numbers, punctuation and common stopwords, then stems words. A saved TF-IDF vectorizer turns the remaining words and word pairs into numeric features. The chosen classifier predicts ham (0) or spam (1).")
    st.write("Compared algorithms: Logistic Regression, Multinomial Naive Bayes, Linear SVM, Decision Tree, Random Forest and K-Nearest Neighbors.")
    st.write("Dataset: [Kaggle Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset), 5,171 original emails. It contains an index column, label, email text and numeric label. The local copy is in data/spam_ham_dataset.csv.")
    st.info("The training data mainly covers older Enron-era mail. Phishing-style examples are demonstrations, not proof that all modern phishing is detected.")
