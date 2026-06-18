import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATA_PATH = Path("data/processed/phishing_emails_clean.csv")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MODEL TRAINING AND EVALUATION")
print("=" * 70)

print(f"Loading cleaned dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nLabel distribution:")
print(df["label_name"].value_counts())

X = df["text"].astype(str)
y = df["label"].astype(int)

print("\nSplitting dataset into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")

# TF-IDF settings are kept moderate for an 8 GB RAM laptop
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = []
best_model_name = None
best_f1 = -1
best_pipeline = None
best_predictions = None

for model_name, classifier in models.items():
    print("\n" + "-" * 70)
    print(f"Training model: {model_name}")
    print("-" * 70)

    pipeline = Pipeline([
        ("tfidf", tfidf),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Safe Email", "Phishing Email"]
    ))

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = model_name
        best_pipeline = pipeline
        best_predictions = predictions

results_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(results_df)

results_path = OUTPUTS_DIR / "model_results.csv"
results_df.to_csv(results_path, index=False)
print(f"\nModel results saved to: {results_path}")

print("\nBest model based on F1-score:")
print(best_model_name)

# Save best model
best_model_path = MODELS_DIR / "best_phishing_model.joblib"
joblib.dump(best_pipeline, best_model_path)
print(f"\nBest model saved to: {best_model_path}")

# Save label mapping
label_mapping = {
    "0": "Safe Email",
    "1": "Phishing Email"
}

label_mapping_path = MODELS_DIR / "label_mapping.json"
with open(label_mapping_path, "w") as f:
    json.dump(label_mapping, f, indent=4)

print(f"Label mapping saved to: {label_mapping_path}")

# Confusion matrix for best model
cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Safe", "Phishing"])
plt.yticks([0, 1], ["Safe", "Phishing"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()

cm_path = OUTPUTS_DIR / "confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
plt.close()

print(f"Confusion matrix saved to: {cm_path}")

# Save classification report for best model
report = classification_report(
    y_test,
    best_predictions,
    target_names=["Safe Email", "Phishing Email"],
    output_dict=True
)

report_path = OUTPUTS_DIR / "classification_report.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print(f"Classification report saved to: {report_path}")

# If Logistic Regression is the best model, save top influential words
# If not, still train a Logistic Regression model for interpretability evidence.
print("\nGenerating interpretable Logistic Regression feature evidence...")

interpretability_pipeline = Pipeline([
    ("tfidf", tfidf),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

interpretability_pipeline.fit(X_train, y_train)

vectorizer = interpretability_pipeline.named_steps["tfidf"]
classifier = interpretability_pipeline.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

features_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

top_phishing_features = features_df.sort_values(
    by="coefficient",
    ascending=False
).head(30)

top_safe_features = features_df.sort_values(
    by="coefficient",
    ascending=True
).head(30)

top_phishing_path = OUTPUTS_DIR / "top_phishing_features.csv"
top_safe_path = OUTPUTS_DIR / "top_safe_features.csv"

top_phishing_features.to_csv(top_phishing_path, index=False)
top_safe_features.to_csv(top_safe_path, index=False)

print(f"Top phishing features saved to: {top_phishing_path}")
print(f"Top safe email features saved to: {top_safe_path}")

# Also save the logistic regression pipeline separately for the web app,
# because it supports confidence scores and feature interpretation.
logistic_model_path = MODELS_DIR / "logistic_regression_phishing_model.joblib"
joblib.dump(interpretability_pipeline, logistic_model_path)

print(f"Logistic Regression model saved to: {logistic_model_path}")

print("\nTraining complete.")
