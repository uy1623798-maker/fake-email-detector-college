"""Run with: streamlit run app.py"""

from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

from gmail_integration import authorization_url, exchange_code, gmail_get, list_messages, message_details, model_reasons, valid_state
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

with st.sidebar:
    st.header("Project information")
    st.write("Dataset: Spam Mails Dataset (Enron email collection)")
    st.write(f"Best model: {best_row['Model']}")
    st.metric("Test accuracy", f"{best_row['Accuracy']:.1%}")
    st.metric("Test F1-score", f"{best_row['F1']:.1%}")
    st.caption("Scores come from one held-out test split, not from the email currently entered.")

detect_tab, gmail_tab, compare_tab, about_tab = st.tabs(["Detect", "Gmail Inbox", "Model Comparison", "About"])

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
                reasons = model_reasons(model, vectorizer, features, prediction)
                if reasons:
                    direction = "spam" if prediction else "legitimate"
                    st.write(f"**Why the model leaned {direction}:** {', '.join(reasons)}")
                else:
                    st.write("**Why:** No strong matching words were found in the model's vocabulary.")
                st.caption("Confidence is the model's estimated probability, not a safety guarantee. Never rely on this result alone for security decisions.")

with gmail_tab:
    st.subheader("Check your Gmail inbox")
    st.write("Connect with Google to scan your emails. This app requests read-only Gmail access and never changes your messages.")
    try:
        oauth = st.secrets["gmail_oauth"]
        client_id = oauth["client_id"]
        client_secret = oauth["client_secret"]
        redirect_uri = oauth["redirect_uri"]
        signing_key = oauth["state_signing_key"]
        configured = all([client_id, client_secret, redirect_uri, signing_key])
    except (FileNotFoundError, KeyError):
        configured = False

    if not configured:
        st.info("Gmail connection needs Google OAuth credentials. Follow the Gmail setup section in README.md, then add the values to Streamlit secrets.")
    else:
        # Google redirects to this same app with a one-time code and signed state.
        if "error" in st.query_params:
            st.warning(f"Google connection was not completed: {st.query_params['error']}")
            st.query_params.clear()
        elif "code" in st.query_params:
            code = st.query_params["code"]
            state = st.query_params.get("state", "")
            st.query_params.clear()  # Keep the one-time code out of the visible URL.
            if not valid_state(state, signing_key):
                st.error("The Google connection expired or could not be verified. Please try again.")
            else:
                try:
                    st.session_state.gmail_token = exchange_code(client_id, client_secret, redirect_uri, code, state)
                    st.session_state.gmail_page_tokens = [None]
                    st.session_state.gmail_page = 0
                    st.rerun()
                except Exception as error:
                    st.error(f"Google connection failed: {error}")

        if "gmail_token" not in st.session_state:
            st.link_button("Connect Gmail", authorization_url(client_id, client_secret, redirect_uri, signing_key), type="primary")
            st.caption("Google will ask you to grant read-only access. Emails are fetched only while you use this page.")
        else:
            if st.button("Disconnect Gmail"):
                for key in ["gmail_token", "gmail_page_tokens", "gmail_page", "gmail_loaded"]:
                    st.session_state.pop(key, None)
                st.rerun()

            st.caption("Browse all mail in pages of 25, including Gmail Spam and Trash. Only the current page is fetched.")
            if "gmail_page_tokens" not in st.session_state:
                st.session_state.gmail_page_tokens = [None]
                st.session_state.gmail_page = 0
            page_number = st.session_state.gmail_page
            if st.button("Load emails", type="primary"):
                st.session_state.gmail_loaded = True
            if st.session_state.get("gmail_loaded", False):
                try:
                    token = st.session_state.gmail_token
                    page = list_messages(token, st.session_state.gmail_page_tokens[page_number], page_size=25)
                    ids = [item["id"] for item in page.get("messages", [])]
                    with st.spinner(f"Checking {len(ids)} emails..."):
                        emails = [message_details(gmail_get(token, f"messages/{message_id}", {"format": "full"})) for message_id in ids]
                    st.write(f"Page {page_number + 1} — {len(emails)} emails")
                    for email in emails:
                        text = f"Subject: {email['subject']}\n{email['body']}"
                        cleaned = clean_email(text)
                        if cleaned:
                            features = vectorizer.transform([cleaned])
                            prediction = int(model.predict(features)[0])
                            confidence = float(model.predict_proba(features)[0, prediction])
                            reasons = model_reasons(model, vectorizer, features, prediction)
                            result = "Fake / Spam" if prediction else "Legitimate"
                        else:
                            prediction, confidence, reasons, result = None, None, [], "Not enough text"
                        with st.expander(f"{result} | {email['subject']} | {email['from']}"):
                            st.write(f"**From:** {email['from']}")
                            st.write(f"**Date:** {email['date']}")
                            st.write(f"**Gmail labels:** {', '.join(email['gmail_labels']) or 'None'}")
                            st.text_area("Email text", email["body"], height=160, disabled=True, key=f"gmail_body_{email['id']}")
                            if confidence is not None:
                                st.write(f"**Model confidence:** {confidence:.1%}")
                                if reasons:
                                    direction = "spam" if prediction else "legitimate"
                                    st.write(f"**Why the model leaned {direction}:** {', '.join(reasons)}")
                                else:
                                    st.write("**Why:** No strong matching words were found in this model's vocabulary.")
                            st.caption("These are influential words in the model, not proof of fraud. The model does not inspect sender authenticity or URL destinations.")
                    previous_col, next_col = st.columns(2)
                    with previous_col:
                        if page_number > 0 and st.button("Previous page"):
                            st.session_state.gmail_page -= 1
                            st.rerun()
                    with next_col:
                        if page.get("nextPageToken") and st.button("Next page"):
                            if len(st.session_state.gmail_page_tokens) == page_number + 1:
                                st.session_state.gmail_page_tokens.append(page["nextPageToken"])
                            st.session_state.gmail_page += 1
                            st.rerun()
                except requests.HTTPError as error:
                    if error.response is not None and error.response.status_code == 401:
                        st.session_state.pop("gmail_token", None)
                        st.warning("Google access expired. Please connect Gmail again.")
                    else:
                        st.error(f"Gmail could not be loaded: {error}")
                except requests.RequestException as error:
                    st.error(f"Gmail could not be loaded: {error}")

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
