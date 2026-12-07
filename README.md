# Fake Email Detector

A beginner-friendly college project that compares six supervised classifiers on email text, then serves the best F1 model in Streamlit.

## Dataset

`data/spam_ham_dataset.csv` is the 5,171-row [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset), obtained from a [public CSV mirror](https://github.com/deepasharma06/Data-607/blob/main/spam_ham_dataset.csv). It contains an original index, a ham/spam label, email text and a numeric label. The notebook prints exact dataset information and cleaning counts.

## Setup and run

From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook fake_email_detector.ipynb
```

Run the notebook **from top to bottom first**. It writes `model_results.csv`, `model.pkl` and `vectorizer.pkl` in this folder. Then launch the frontend:

```powershell
streamlit run app.py
```

For a new environment, NLTK downloads stopwords and WordNet in the notebook. Keep `preprocessing.py` next to the notebook and app; both import its `clean_email` function.

## Method

The notebook removes missing/duplicate emails, encodes ham as 0 and spam as 1, cleans text, makes a stratified 80/20 split, and fits TF-IDF on training text only. It compares Logistic Regression, Multinomial Naive Bayes, Linear SVM, Decision Tree, Random Forest and KNN with accuracy, precision, recall, F1, reports and confusion matrices. The highest F1 model is saved; a model without `predict_proba` is calibrated using training data for the app's confidence display.

The held-out score is a dataset estimate. This older corpus does not establish reliability on modern phishing, and the classifier does not inspect sender identity or URL destinations. Treat predictions as guidance only.

## Connect Gmail

The **Gmail Inbox** tab uses Google's official Gmail API with the `gmail.readonly` scope. It fetches 25 messages per page, including Gmail Spam and Trash, and displays each message's model prediction, confidence, and words that influenced the result. It does not change messages. The Google OAuth token stays in the current Streamlit session and is cleared when you click **Disconnect Gmail**. The app does not store mailbox contents in project files.

To enable the button on this deployment:

1. In [Google Cloud Console](https://console.cloud.google.com/), create or select a project and [enable the Gmail API](https://console.cloud.google.com/apis/library/gmail.googleapis.com).
2. Configure the [OAuth consent screen](https://console.cloud.google.com/auth/overview). For a testing app, add your Gmail address as a test user. Add the scope `https://www.googleapis.com/auth/gmail.readonly`. Google may require verification before public users can authorize this restricted Gmail scope.
3. Create an **OAuth client ID** of type **Web application**. Add this exact authorized redirect URI: `https://fake-email-detector-college.streamlit.app/`.
4. In the Streamlit Community Cloud app dashboard, open **Settings → Secrets** and enter the following TOML using the client ID and secret from Google. Generate a long random signing key; never commit these values to GitHub.

```toml
[gmail_oauth]
client_id = "YOUR_WEB_CLIENT_ID"
client_secret = "YOUR_WEB_CLIENT_SECRET"
redirect_uri = "https://fake-email-detector-college.streamlit.app/"
state_signing_key = "YOUR_LONG_RANDOM_SIGNING_KEY"
```

5. Save the secrets, open the live app, click **Connect Gmail**, and approve Google's read-only access prompt. Then click **Load emails** and use **Next page** to browse the mailbox.

For local testing, put those values in `.streamlit/secrets.toml` and register your exact local redirect URI with Google. The file is ignored by Git.

Google's [web server OAuth flow](https://developers.google.com/identity/protocols/oauth2/web-server) and [Gmail messages API](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/list) explain the required setup. The “why” terms are linear-model feature contributions, not evidence that a sender or link is malicious.
