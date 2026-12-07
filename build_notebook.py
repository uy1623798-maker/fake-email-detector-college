"""Create the beginner-friendly notebook; run this only when editing its lessons."""
import nbformat as nbf

book = nbf.v4.new_notebook()
cells = []


def section(explanation, code):
    cells.append(nbf.v4.new_markdown_cell(explanation))
    cells.append(nbf.v4.new_code_cell(code))


cells.append(nbf.v4.new_markdown_cell("""# Fake Email Detector

**Aim:** Classify emails as legitimate (ham, 0) or fake/spam (1).

**Problem:** Unwanted and deceptive emails can look similar to normal mail. We compare six supervised learning algorithms on labeled emails, choose the one with the best F1-score on a held-out test set, and save it for a Streamlit app. A spam label is not a complete phishing diagnosis."""))

section("## 1. Import libraries\nThese packages load data, draw charts, clean text, train models, evaluate predictions and save the fitted objects.", """from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from preprocessing import clean_email
print('Libraries imported successfully.')""")

section("## 2. Download NLTK resources\nStopwords remove very common English words. WordNet is downloaded for future lemmatization experiments; this project uses stemming. Resources are stored inside this project for the app too.", """NLTK_DIR = Path('nltk_data').resolve()
nltk.data.path.insert(0, str(NLTK_DIR))
for package in ['stopwords', 'wordnet']:
    try:
        nltk.data.find(f'corpora/{package}.zip')
        print(f'{package} already available.')
    except LookupError:
        ok = nltk.download(package, download_dir=str(NLTK_DIR), quiet=True)
        assert ok, f'Could not download {package}; check your internet connection.'
print('NLTK stopwords and wordnet are ready.')""")

section("## 3. Load the email dataset\n**Dataset:** Spam Mails Dataset (Enron emails). **Source:** https://www.kaggle.com/datasets/venky73/spam-mails-dataset . The bundled CSV is a public mirror of this dataset. Expected raw size is **5,171 rows and 4 columns**: `Unnamed: 0` is the original row identifier; `label` is ham/spam; `text` is the email content; `label_num` is the original numeric label (ham=0, spam=1). We print the actual file details below.", """DATA_FILE = Path('data/spam_ham_dataset.csv')
df = pd.read_csv(DATA_FILE)
print('Dataset: Spam Mails Dataset (Enron emails)')
print('Source: https://www.kaggle.com/datasets/venky73/spam-mails-dataset')
print('Local file:', DATA_FILE)
print('Rows:', len(df), '| Columns:', len(df.columns))
print('Column names:', list(df.columns))
print('Column meanings: Unnamed: 0 = original index; label = ham/spam; text = email text; label_num = numeric ham/spam label')
assert {'label', 'text'}.issubset(df.columns), 'Expected label and text columns are missing.'""")

section("## 4. Explore the data\nPreview both ends of the table, its shape, types and summary statistics. Count missing values, duplicates and class balance before changing anything.", """print('FIRST FIVE ROWS:')
display(df.head())
print('LAST FIVE ROWS:')
display(df.tail())
print('SHAPE:', df.shape)
print('COLUMN TYPES AND NON-NULL COUNTS:')
df.info()
print('DESCRIPTIVE SUMMARY:')
display(df.describe(include='all'))
print('MISSING VALUES PER COLUMN:')
print(df.isna().sum().to_string())
print('Duplicate email texts:', df.duplicated(subset=['text']).sum())
counts = df['label'].value_counts()
distribution = pd.DataFrame({'Count': counts, 'Percent': (counts / len(df) * 100).round(2)})
print('CLASS DISTRIBUTION:')
display(distribution)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
counts.plot.bar(ax=axes[0], title='Email counts', color=['steelblue', 'salmon'])
counts.plot.pie(ax=axes[1], autopct='%1.1f%%', title='Class share')
axes[1].set_ylabel('')
plt.tight_layout()
plt.show()""")

section("## 5. Remove missing rows and repeated emails\nAn empty label or email cannot train a classifier. We also remove duplicate email text to avoid giving repeated messages extra weight. Each shape is printed before and after.", """print('Before dropping null label/text rows:', df.shape)
df = df.dropna(subset=['label', 'text']).copy()
print('After dropping null rows:', df.shape)
print('Before dropping duplicate email texts:', df.shape)
df = df.drop_duplicates(subset=['text']).copy()
print('After dropping duplicates:', df.shape)""")

section("## 6. Encode labels and clean text\nMap ham to **0** and spam to **1**. The shared `clean_email` function lowercases, removes URLs, HTML, numbers, punctuation and stopwords, then applies Porter stemming. The app imports this exact function too.", """print('Before label conversion:', df.shape)
df['target'] = df['label'].str.lower().str.strip().map({'ham': 0, 'spam': 1})
assert df['target'].notna().all(), 'Unexpected label value found.'
df['target'] = df['target'].astype(int)
print('After label conversion:', df.shape)
print('Label mapping: legitimate/ham=0; fake/spam=1')
print('Before text cleaning:', df.shape)
df['clean_text'] = df['text'].map(clean_email)
df = df[df['clean_text'].str.len() > 0].copy()
print('After text cleaning and removal of empty results:', df.shape)
print('FIVE EMAILS BEFORE AND AFTER CLEANING:')
display(df[['text', 'clean_text']].head(5))""")

section("## 7. Split the data\nUse 80% for training and 20% for final testing. Stratification keeps the ham/spam proportion similar in both parts. The fixed seed makes the split repeatable. Splitting before TF-IDF prevents vocabulary information from the test set leaking into training.", """X_train_text, X_test_text, y_train, y_test = train_test_split(df['clean_text'], df['target'], test_size=0.20, stratify=df['target'], random_state=42)
print('Training emails:', len(X_train_text))
print('Test emails:', len(X_test_text))
print('Training class counts:', y_train.value_counts().to_dict())
print('Test class counts:', y_test.value_counts().to_dict())""")

section("## 8. TF-IDF features\nTF-IDF gives more weight to words that are useful in a particular email and less weight to words common across many emails. We keep up to 5,000 single words and two-word phrases. **Fit only on training text**, then transform the test text with the same vocabulary.", """vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)
print('Training feature matrix:', X_train.shape)
print('Test feature matrix:', X_test.shape)""")

section("## 9. Evaluation helper\nEvery classifier is judged on the same untouched test set. Precision asks how many flagged emails were really spam; recall asks how many spam emails were found. F1 balances both. The heatmap shows correct and incorrect predictions.", """results = []
trained_models = {}

def evaluate_model(name, model):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    scores = {'Model': name,
              'Accuracy': accuracy_score(y_test, predictions),
              'Precision': precision_score(y_test, predictions, zero_division=0),
              'Recall': recall_score(y_test, predictions, zero_division=0),
              'F1': f1_score(y_test, predictions, zero_division=0)}
    results.append(scores)
    trained_models[name] = model
    print('\\nMODEL:', name)
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1']:
        print(f'{metric}: {scores[metric]:.4f}')
    print('FULL CLASSIFICATION REPORT:')
    print(classification_report(y_test, predictions, target_names=['Legitimate', 'Spam'], zero_division=0))
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    print('CONFUSION MATRIX (rows=actual, columns=predicted):\\n', matrix)
    plt.figure(figsize=(4, 3))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Legitimate', 'Spam'], yticklabels=['Legitimate', 'Spam'])
    plt.title(name)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()""")

models = [
    ("Logistic Regression", "Logistic Regression learns a weighted score for each feature and converts it to a class probability.", "LogisticRegression(max_iter=1000, random_state=42)"),
    ("Multinomial Naive Bayes", "Naive Bayes combines word evidence using a simplifying independence assumption. It often works well on text counts and TF-IDF.", "MultinomialNB()"),
    ("Linear SVM", "A linear support vector machine finds a boundary with a wide margin between the two classes.", "LinearSVC(random_state=42)"),
    ("Decision Tree", "A decision tree asks a sequence of yes/no questions about feature values.", "DecisionTreeClassifier(random_state=42)"),
    ("Random Forest", "A random forest combines many trees trained on different samples and features.", "RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)"),
    ("K-Nearest Neighbors", "KNN votes using the most similar training emails in TF-IDF space.", "KNeighborsClassifier(n_neighbors=5, metric='cosine', algorithm='brute')"),
]
for name, explanation, expression in models:
    section(f"## Model: {name}\n{explanation} We print all four scores, a full report and a confusion matrix.", f"evaluate_model({name!r}, {expression})")

section("## 10. Compare models\nPut all scores in one table, save them for the app, and plot accuracy and F1. Choose the highest test F1; accuracy breaks ties.", """results_df = pd.DataFrame(results).sort_values(['F1', 'Accuracy'], ascending=False).reset_index(drop=True)
print('MODEL COMPARISON:')
display(results_df)
results_df.to_csv('model_results.csv', index=False)
print('Saved model_results.csv')
results_df.set_index('Model')[['Accuracy', 'F1']].plot.bar(figsize=(10, 4), ylim=(0, 1), rot=30)
plt.title('Model accuracy and F1 on held-out emails')
plt.ylabel('Score')
plt.tight_layout()
plt.show()
best_row = results_df.iloc[0]
best_name = best_row['Model']
best_model = trained_models[best_name]
print(f"Best Model: {best_name} with F1 = {best_row['F1']:.4f} and Accuracy = {best_row['Accuracy']:.4f}")""")

section("## 11. Estimate confidence and try sample emails\nSome classifiers have no built-in probabilities. We calibrate the selected model on training data only, using fixed five-fold cross-validation. This creates an estimated probability for the app; it is not a guarantee. The held-out comparison scores above still refer to the original classifier.", """if hasattr(best_model, 'predict_proba'):
    deployed_model = best_model
    print('Selected model already supports probability estimates.')
else:
    deployed_model = CalibratedClassifierCV(best_model, cv=5)
    deployed_model.fit(X_train, y_train)
    print('Calibrated selected model using training data only.')

sample_emails = [
    'Subject: Free cash prize! Claim your reward now and win money today.',
    'Subject: Urgent account alert. Verify your bank password at https://example.com/login immediately.',
    'Subject: Team meeting. Hi Sam, can we meet at 10 tomorrow to review the report? Thanks.',
    'Subject: Your library book is due Friday. Please return it to the front desk.'
]
for email in sample_emails:
    features = vectorizer.transform([clean_email(email)])
    label = int(deployed_model.predict(features)[0])
    confidence = float(deployed_model.predict_proba(features)[0, label])
    print(f'Email: {email}\\nPrediction: {"Fake / Spam" if label else "Legitimate"}; confidence: {confidence:.1%}\\n')""")

section("## 12. Save the fitted objects\nThe app must use the same trained model and TF-IDF vocabulary. Joblib stores both files in the project root.", """joblib.dump(deployed_model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print('Saved model.pkl and vectorizer.pkl')
print(f"Deployment model: {best_name}; held-out F1={best_row['F1']:.4f}; accuracy={best_row['Accuracy']:.4f}")""")

cells.append(nbf.v4.new_markdown_cell("""## Conclusion

The comparison table above reports the held-out accuracy, precision, recall and F1 of all six algorithms. The highest F1 model is selected automatically and saved for Streamlit. These results describe this dataset and split, not guaranteed performance on new mail. The corpus is mostly older Enron-era mail; real phishing can be different, and removing URLs means the model cannot inspect destination domains. Future work could use newer labeled phishing emails, inspect URL and sender features, tune thresholds on a separate validation set, and evaluate on an independent corpus."""))

book.cells = cells
book.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(book, 'fake_email_detector.ipynb')
print(f'Wrote {len(cells)} notebook cells.')
