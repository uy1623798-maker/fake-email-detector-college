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
