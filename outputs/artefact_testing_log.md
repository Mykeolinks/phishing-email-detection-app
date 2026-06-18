# Artefact Testing Log

## Project Artefact
Interpretable Phishing Email Detection Web Application

## Testing Date
June 2026

## Model Used in Web Application
Logistic Regression with TF-IDF feature extraction.

## Dataset
Kaggle Phishing Email Detection dataset.

## Test Case 1: Phishing Email

### Input
Dear customer, your bank account has been suspended due to unusual activity. Please click here to verify your account immediately and avoid permanent closure.

### Expected Result
Phishing Email

### Actual Result
Phishing Email

### Confidence Score
95.58%

### Safe Email Probability
4.42%

### Phishing Email Probability
95.58%

### Interpretation Evidence
The application identified warning indicators including urgency, account verification request, financial language, suspicious link language and threat/fear language.

### Test Outcome
Pass

---

## Test Case 2: Safe Email

### Input
Hi Sarah, I have attached the agenda for tomorrow's team meeting. Please review it when you have time and let me know if you would like to add any discussion points.

### Expected Result
Safe Email

### Actual Result
Safe Email

### Confidence Score
97.63%

### Safe Email Probability
97.63%

### Phishing Email Probability
2.37%

### Interpretation Evidence
No simple rule-based warning indicators were found. The model-based explanation showed mostly safe-email feature contributions.

### Test Outcome
Pass

---

## Summary
The artefact successfully classified both a phishing-style email and a normal safe email. The system also provided confidence scores, probability values, warning indicators and model-based explanations. These results show that the artefact meets its core functional requirements.
