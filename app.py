"""Cathay Pacific - Suspicious Message Triage (ISOM5160 course prototype).

Two Hugging Face pipelines feed one analyst-facing Streamlit app:

1. Email triage : pipeline("text-classification") on the fine-tuned
                  phishing-vs-benign transformer.
2. Topic router : pipeline("zero-shot-classification"), no fine-tuning, that
                  routes an already-flagged email to the right analyst queue
                  (account login / payment request / other).

The app is a triage aid: it ranks emails for human review and never
blocks or deletes anything automatically.
"""

import pandas as pd
import streamlit as st
from transformers import pipeline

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
TOPIC_TEST_ACCURACY = 0.822  # 90 held-out topic emails (selection_topics.csv)

TOPIC_LABELS = {
    "login": "an account login, password or verification request",
    "payment": "a payment, invoice or billing request",
    "other": "a document-sharing or delivery notification",
}
HYPOTHESIS_TEMPLATE = "This email is about {}."

QUEUES = {
    "login": ("Account-security queue", "high"),
    "payment": ("Payment / invoice-fraud queue", "high"),
    "other": ("General phishing queue", "normal"),
}

EMAIL_EXAMPLE = (
    "Congratulations! You have been selected for a HKD 5,000 travel voucher. "
    "Claim it now by entering your card details at "
    "http://cx-prize.example/claim within 12 hours."
)
TOPIC_EXAMPLE = (
    "Dear customer, we could not debit your stored card for booking CX2501. "
    "To keep the reservation, update your payment details within 24 hours: "
    "http://cx-payment.example/update. Cathay Pacific Billing Team."
)

ACTIONS = {
    1: "Send to the analyst queue and verify the sender before any link is opened.",
    0: "No action needed; treat as routine mail unless the user reports it.",
}


@st.cache_resource(show_spinner="Loading email triage model ...")
def load_email_pipeline():
    """Fine-tuned classifier served through a Hugging Face text-classification pipeline."""
    return pipeline(
        "text-classification",
        model=FINETUNED_MODEL_ID,
        tokenizer=FINETUNED_MODEL_ID,
        device=-1,
        top_k=None,
        function_to_apply="softmax",
    )


@st.cache_resource(show_spinner="Loading topic routing model ...")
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


def phishing_label(classifier) -> str:
    """Return the output label that carries the phishing score."""
    id2label = classifier.model.config.id2label or {}
    for name in id2label.values():
        if "phish" in str(name).lower():
            return str(name)
    return str(id2label.get(1, id2label.get("1", "LABEL_1")))


def triage_email(text: str) -> tuple[int, float]:
    """Return (predicted label, phishing probability) for one email."""
    classifier = load_email_pipeline()
    outputs = classifier(
        text, truncation=True, max_length=EMAIL_MAX_LENGTH, top_k=None
    )
    scores = {item["label"]: float(item["score"]) for item in outputs}
    phishing_probability = scores[phishing_label(classifier)]
    label = int(phishing_probability >= PHISHING_THRESHOLD)
    return label, phishing_probability


def route_email(text: str) -> pd.DataFrame:
    """Zero-shot topic scores that decide the analyst queue for one email."""
    classifier = load_zero_shot_pipeline()
    result = classifier(
        text, candidate_labels=list(TOPIC_LABELS.values()),
        hypothesis_template=HYPOTHESIS_TEMPLATE,
    )
    phrase_to_topic = {phrase: topic for topic, phrase in TOPIC_LABELS.items()}
    topics = [phrase_to_topic[label] for label in result["labels"]]
    return pd.DataFrame({
        "Topic": topics,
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


def render_route_results(scores: pd.DataFrame) -> None:
    topic = scores.iloc[0]["Topic"]
    queue, priority = QUEUES[topic]
    st.info(
        f"Routed to the **{queue}** (topic **{topic}**, score "
        f"{scores.iloc[0]['Score']:.3f}, priority {priority})."
    )
    st.write(
        "Use this routing only for emails the triage step has already flagged. "
        "The zero-shot score is a ranking signal, not a calibrated probability; "
        "the analyst can rename or add routing topics without retraining the "
        "model."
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
            "- **Email triage**: Hugging Face `pipeline(\"text-classification\")` "
            "on a transformer fine-tuned with a public phishing email corpus.\n"
            "- **Topic routing**: Hugging Face `pipeline(\"zero-shot-classification\")` "
            "that sends an already-flagged email to the login, payment or other "
            "analyst queue without retraining.\n"
            "- All processing runs in English, matching the company context "
            "and the test data."
        )
        st.header("Measured held-out accuracy")
        st.markdown(
            f"- Fine-tuned email triage: **{FINETUNED_TEST_ACCURACY:.1%}** "
            "(1,000 emails)\n"
            f"- Zero-shot topic routing: **{TOPIC_TEST_ACCURACY:.1%}** "
            "(90 emails, 30 per topic)"
        )

    triage_tab, route_tab = st.tabs(
        ["Email triage (fine-tuned)", "Topic routing (zero-shot)"]
    )

    with triage_tab:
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

    with route_tab:
        st.caption(
            "Run this after the email is flagged as phishing: it assigns the "
            "analyst queue (login, payment or general)."
        )
        route_text = st.text_area(
            "Paste the flagged email", value=TOPIC_EXAMPLE, height=160
        )
        if st.button("Route email"):
            error = validate_input(route_text)
            if error:
                st.warning(error)
            else:
                try:
                    scores = route_email(route_text)
                except Exception as exc:
                    st.error(f"The routing model could not score this message: {exc}")
                else:
                    render_route_results(scores)


if __name__ == "__main__":
    main()
