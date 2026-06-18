from pathlib import Path
import re

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/logistic_regression_phishing_model.joblib")
RESULTS_PATH = Path("outputs/model_results.csv")
TOP_PHISHING_FEATURES_PATH = Path("outputs/top_phishing_features.csv")
TESTING_LOG_PATH = Path("outputs/artefact_testing_log.md")


st.set_page_config(
    page_title="Interpretable Phishing Email Detection",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_results():
    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)
    return pd.DataFrame()


@st.cache_data
def load_top_phishing_features():
    if TOP_PHISHING_FEATURES_PATH.exists():
        return pd.read_csv(TOP_PHISHING_FEATURES_PATH)
    return pd.DataFrame()


pipeline = load_model()
model_results = load_model_results()
top_phishing_features = load_top_phishing_features()


def find_warning_indicators(email_text: str):
    warning_patterns = {
        "Urgency": [
            "urgent", "immediately", "act now", "limited time", "final notice",
            "within 24 hours", "as soon as possible"
        ],
        "Account or login request": [
            "verify your account", "confirm your account", "login", "log in",
            "password", "username", "credentials", "security update"
        ],
        "Financial language": [
            "bank", "payment", "invoice", "refund", "transaction", "credit card",
            "billing", "account suspended"
        ],
        "Suspicious link language": [
            "click here", "open link", "follow this link", "http://", "https://",
            "bit.ly", "tinyurl"
        ],
        "Threat or fear language": [
            "suspended", "locked", "terminated", "unauthorized", "breach",
            "compromised", "failure to respond"
        ],
        "Reward or prize language": [
            "winner", "prize", "congratulations", "claim", "gift card",
            "lottery", "free"
        ]
    }

    found = {}
    text_lower = email_text.lower()

    for category, patterns in warning_patterns.items():
        matches = [pattern for pattern in patterns if pattern in text_lower]
        if matches:
            found[category] = matches

    return found


def get_model_explanation(email_text: str, top_n: int = 8):
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    vectorised_text = vectorizer.transform([email_text])
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    non_zero_indices = vectorised_text.nonzero()[1]
    contributions = []

    for index in non_zero_indices:
        feature = feature_names[index]
        tfidf_value = vectorised_text[0, index]
        coefficient = coefficients[index]
        contribution = tfidf_value * coefficient

        contributions.append({
            "feature": feature,
            "contribution": float(contribution)
        })

    if not contributions:
        return pd.DataFrame()

    explanation_df = pd.DataFrame(contributions)
    explanation_df["absolute_contribution"] = explanation_df["contribution"].abs()

    return explanation_df.sort_values(
        by="absolute_contribution",
        ascending=False
    ).head(top_n)[["feature", "contribution"]]


def clean_display_text(text: str, max_chars: int = 600):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


# Sidebar
with st.sidebar:
    st.header("About the Artefact")
    st.write(
        "This artefact is a machine learning web application for classifying "
        "email text as either safe or phishing."
    )

    st.write("**Development approach:**")
    st.write("- Public Kaggle dataset")
    st.write("- TF-IDF feature extraction")
    st.write("- Logistic Regression classifier")
    st.write("- Streamlit web interface")
    st.write("- Rule-based and model-based interpretation")

    st.write("**Important limitation:**")
    st.write(
        "The tool supports decision-making but cannot guarantee that every email "
        "is correctly classified. It should be used alongside wider cyber security controls."
    )

    if TESTING_LOG_PATH.exists():
        with open(TESTING_LOG_PATH, "r", encoding="utf-8") as f:
            testing_log = f.read()

        st.download_button(
            label="Download Testing Log",
            data=testing_log,
            file_name="artefact_testing_log.md",
            mime="text/markdown"
        )


# Main app
st.title("🛡️ Interpretable Phishing Email Detection Web Application")

st.write(
    "This web application uses a trained machine learning model to classify email text "
    "as either **Safe Email** or **Phishing Email**. It also provides a confidence score, "
    "rule-based warning indicators and model-based explanations to support interpretation."
)

st.warning(
    "This tool is for educational and decision-support purposes only. "
    "It should not replace professional cyber security tools or human judgement."
)

st.divider()

left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Email Text Input")

    email_text = st.text_area(
        "Paste the email text you want to analyse:",
        height=250,
        placeholder=(
            "Example: Dear customer, your account has been suspended. "
            "Please click here to verify your account immediately."
        )
    )

    analyse_button = st.button("Analyse Email", type="primary")


with right_col:
    st.subheader("Model Information")
    st.write("**Model used:** Logistic Regression")
    st.write("**Feature extraction:** TF-IDF")
    st.write("**Dataset:** Kaggle Phishing Email Detection dataset")
    st.write("**Classes:** Safe Email / Phishing Email")

    if not model_results.empty:
        st.write("**Model comparison:**")
        st.dataframe(model_results, use_container_width=True)


st.divider()

if analyse_button:
    if not email_text.strip():
        st.error("Please paste an email message before analysing.")
    else:
        prediction = pipeline.predict([email_text])[0]
        probabilities = pipeline.predict_proba([email_text])[0]

        safe_probability = probabilities[0]
        phishing_probability = probabilities[1]

        if prediction == 1:
            result_label = "Phishing Email"
            confidence = phishing_probability
            st.error(f"Prediction: {result_label}")
        else:
            result_label = "Safe Email"
            confidence = safe_probability
            st.success(f"Prediction: {result_label}")

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            st.metric("Confidence Score", f"{confidence * 100:.2f}%")

        with metric_col2:
            st.metric("Safe Email Probability", f"{safe_probability * 100:.2f}%")

        with metric_col3:
            st.metric("Phishing Email Probability", f"{phishing_probability * 100:.2f}%")

        st.divider()

        st.subheader("Interpretation")

        warning_indicators = find_warning_indicators(email_text)

        if warning_indicators:
            st.write("The following rule-based warning indicators were found:")

            for category, matches in warning_indicators.items():
                st.write(f"**{category}:** {', '.join(matches)}")
        else:
            st.write(
                "No simple rule-based warning indicators were found. "
                "The model prediction is based on learned text patterns from the dataset."
            )

        st.subheader("Model-Based Explanation")

        explanation_df = get_model_explanation(email_text)

        if not explanation_df.empty:
            st.write(
                "Positive contribution values push the prediction towards **phishing**. "
                "Negative contribution values push the prediction towards **safe email**."
            )
            st.dataframe(explanation_df, use_container_width=True)
        else:
            st.write("No clear model-based features were available for explanation.")

        st.subheader("Analysed Email Preview")
        st.write(clean_display_text(email_text))

else:
    st.info("Paste an email message above and click **Analyse Email** to test the artefact.")


st.divider()

with st.expander("View top phishing-related features learned by the model"):
    if not top_phishing_features.empty:
        st.dataframe(top_phishing_features, use_container_width=True)
    else:
        st.write("Top phishing feature file not found.")

with st.expander("View project limitations"):
    st.write(
        "- The model was trained on a public dataset and may not capture every new phishing tactic.\n"
        "- Very short emails may not contain enough information for reliable classification.\n"
        "- The model analyses text only and does not inspect attachments, sender reputation or live URLs.\n"
        "- False positives and false negatives are possible.\n"
        "- The application should support, not replace, human judgement and professional security tools."
    )
