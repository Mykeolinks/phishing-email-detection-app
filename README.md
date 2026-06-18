# Interpretable Phishing Email Detection Web Application

## Project Overview
This project develops an interpretable machine learning web application for phishing email detection using a public Kaggle dataset.

The application allows a user to paste email text and receive:
- A Safe Email or Phishing Email prediction
- A confidence score
- Safe and phishing probability values
- Rule-based warning indicators
- Model-based feature explanations

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Streamlit
- Joblib
- Matplotlib

## Dataset
The project uses the Kaggle Phishing Email Detection dataset. The dataset contains labelled safe and phishing emails.

## Models Compared
Three machine learning models were trained and evaluated:
- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM

Linear SVM achieved the highest F1-score, while Logistic Regression was selected for the web application because it supports probability scores and model-based interpretability.

## Web Application
Run the app using this command:

streamlit run app/app.py

## Outputs
The project produces:
- Cleaned dataset
- Model comparison results
- Confusion matrix
- Classification report
- Trained model files
- Interpretable feature evidence
- Artefact testing log
- Screenshots of the working web application

## Limitations
The application is an educational decision-support tool. It does not inspect attachments, sender reputation, live URLs or email headers. False positives and false negatives remain possible.
