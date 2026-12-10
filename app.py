"""Cathay Pacific - Suspicious Message Triage (ISOM5160 course prototype).

Two Hugging Face pipelines feed one analyst-facing Streamlit app:

1. Email triage   : fine-tuned transformer classifier (phishing vs benign).
2. SMS risk tag   : zero-shot NLI pipeline (no fine-tuning) that scores
                    analyst-defined categories for forwarded messages.

The app is a triage aid: it ranks messages for human review and never
blocks or deletes anything automatically.
"""

import pandas as pd
import streamlit as st
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FINETUNED_MODEL_ID = "lxt1012/cathay-phishing-triage"  # public Hub repo
ZERO_SHOT_MODEL_ID = "MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33"

EMAIL_MAX_LENGTH = 256
PHISHING_THRESHOLD = 0.50  # analyst queue cut-off for the email pipeline
MIN_INPUT_CHARS = 20

# Held-out results measured by the submitted programs (see report).
FINETUNED_TEST_ACCURACY = 0.991  # 1,000 held-out emails (finetuned_metrics.json)
ZERO_SHOT_TEST_ACCURACY = 0.770  # 200 held-out SMS (selection_zero_shot.csv)

ZERO_SHOT_LABELS = ["a phishing or scam message", "a legitimate message"]
HYPOTHESIS_TEMPLATE = "This message is {}."

EMAIL_EXAMPLE = (
    "Congratulations! You have been selected for a HKD 5,000 travel voucher. "
    "Claim it now by entering your card details at "
    "http://cx-prize.example/claim within 12 hours."
)
SMS_EXAMPLE = (
    "CX: Your flight refund of HKD 1,280 is pending. Confirm your bank "
    "details here: http://cx-refund.example within 48 hours or the refund "
    "will expire."
)

ACTIONS = {
    1: "Send to the analyst queue and verify the sender before any link is opened.",
    0: "No action needed; treat as routine mail unless the user reports it.",
}


@st.cache_resource(show_spinner="Loading email triage model ...")
def load_email_model():
    """Fine-tuned classifier plus tokenizer, shared across sessions."""
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(FINETUNED_MODEL_ID)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="Loading message tagging model ...")
def load_zero_shot_pipeline():
    """Zero-shot NLI pipeline, CPU is sufficient for analyst-scale volumes."""
    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL_ID, device=-1)


def validate_input(text: str) -> str | None:
    """Return an error message when the analyst input cannot be scored."""
    if not text or not text.strip():
        return "Please paste the message text first."
    if len(text.strip()) < MIN_INPUT_CHARS:
        return f"Please provide at least {MIN_INPUT_CHARS} characters of message text."
    return None


def triage_email(text: str) -> tuple[int, float]:
    """Return (predicted label, phishing probability) for one email."""
    tokenizer, model = load_email_model()
    encoded = tokenizer(
        text, truncation=True, max_length=EMAIL_MAX_LENGTH, return_tensors="pt"
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0]
    phishing_probability = float(probabilities[1])
    label = int(phishing_probability >= PHISHING_THRESHOLD)
    return label, phishing_probability


def tag_message(text: str) -> pd.DataFrame:
    """Zero-shot category scores for one forwarded SMS message."""
    classifier = load_zero_shot_pipeline()
    result = classifier(
        text, candidate_labels=ZERO_SHOT_LABELS,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
    )
    return pd.DataFrame({
        "Category": result["labels"],
        "Score": [round(score, 4) for score in result["scores"]],
    })


def render_email_results(label: int, probability: float) -> None:
    verdict = "likely phishing" if label else "likely benign"
    if label:
        st.error(f"Verdict: {verdict} (phishing probability {probability:.1%}).")
    else:
        st.success(f"Verdict: {verdict} (phishing probability {probability:.1%}).")
    st.write(
        f"The model reviewed this email and rates it **{verdict}** with "
        f"{max(probability, 1 - probability):.1%} confidence. "
        f"{ACTIONS[label]} The analyst queue cut-off is {PHISHING_THRESHOLD:.0%} "
        "phishing probability."
    )
    st.dataframe(
        pd.DataFrame({
            "Label": ["benign", "phishing"],
            "Probability": [round(1 - probability, 4), round(probability, 4)],
        }),
        use_container_width=True,
        hide_index=True,
    )


def render_message_results(scores: pd.DataFrame) -> None:
    top = scores.iloc[0]
    is_risk = top["Category"] == ZERO_SHOT_LABELS[0]
    if is_risk:
        st.error(f"Top category: {top['Category']} (score {top['Score']:.3f}).")
        st.write(
            "This message matches a scam pattern. Forward it with the category "
            "tag to the fraud team, and remind the customer that Cathay Pacific "
            "never asks for banking details by SMS."
        )
    else:
        st.success(f"Top category: {top['Category']} (score {top['Score']:.3f}).")
        st.write(
            "No scam pattern dominates. Keep the message for reference unless "
            "the customer reports further suspicious contact."
        )
    st.dataframe(scores, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Cathay Pacific - Message Triage", page_icon="🛡️")
    st.title("Cathay Pacific - Suspicious Message Triage")
    st.caption(
        "Prototype for the ISOM5160 course project. A triage aid for the "
        "security-operations team; it never blocks or deletes messages."
    )

    with st.sidebar:
        st.header("About this app")
        st.markdown(
            "- **Email triage**: transformer classifier fine-tuned on a "
            "public phishing email corpus.\n"
            "- **SMS risk tagging**: zero-shot model that scores analyst "
            "categories without retraining.\n"
            "- All processing runs in English, matching the company context "
            "and the test data."
        )
        st.header("Measured held-out accuracy")
        st.markdown(
            f"- Fine-tuned email triage: **{FINETUNED_TEST_ACCURACY:.1%}** "
            "(1,000 emails)\n"
            f"- Zero-shot SMS tagging: **{ZERO_SHOT_TEST_ACCURACY:.1%}** "
            "(200 messages)"
        )

    email_tab, sms_tab = st.tabs(["Email triage (fine-tuned)", "SMS risk tagging (zero-shot)"])

    with email_tab:
        email_text = st.text_area(
            "Paste the full email (headers optional)", value=EMAIL_EXAMPLE, height=200
        )
        if st.button("Triage email", type="primary"):
            error = validate_input(email_text)
            if error:
                st.warning(error)
            else:
                try:
                    label, probability = triage_email(email_text)
                except Exception as exc:
                    st.error(f"The email model could not score this message: {exc}")
                else:
                    render_email_results(label, probability)

    with sms_tab:
        sms_text = st.text_area(
            "Paste the forwarded SMS / chat message", value=SMS_EXAMPLE, height=160
        )
        if st.button("Tag message"):
            error = validate_input(sms_text)
            if error:
                st.warning(error)
            else:
                try:
                    scores = tag_message(sms_text)
                except Exception as exc:
                    st.error(f"The tagging model could not score this message: {exc}")
                else:
                    render_message_results(scores)


if __name__ == "__main__":
    main()
