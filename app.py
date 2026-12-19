"""
Where Did My Money Go?  -  Personal Spending Behavior Classification
Jalankan:  streamlit run app.py
"""
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Where Did My Money Go?", page_icon="💸", layout="centered")

# Model dimuat dari file JSON (koefisien Logistic Regression hasil train_model.py).
# Prediksi dihitung dengan numpy, sehingga app ini tidak membutuhkan scikit-learn.
with open("models/model_params.json") as f:
    ARTIFACT = json.load(f)
CLASSES = ["Low", "Moderate", "High"]          # urutan tampilan
BOUNDS = ARTIFACT["boundaries"]                # [[rasio, kelas_sebelum, kelas_sesudah], ...]


def predict_proba(ratio: float) -> dict:
    """Logistic Regression multinomial: standardisasi -> skor linear -> softmax."""
    x = (ratio - ARTIFACT["scaler_mean"][0]) / ARTIFACT["scaler_scale"][0]
    logits = np.array(ARTIFACT["coef"])[:, 0] * x + np.array(ARTIFACT["intercept"])
    e = np.exp(logits - logits.max())
    return dict(zip(ARTIFACT["classes"], e / e.sum()))

COLORS = {"Low": "#2e9e5b", "Moderate": "#e0a100", "High": "#d64545"}
MEANING = {
    "Low": "Your spending is small relative to your income. Most of your money stays with you.",
    "Moderate": "Your spending takes a balanced share of your income, with a reasonable amount left over.",
    "High": "Your spending takes up most of your income. Little is left for savings or surprises.",
}

def rp(x: float) -> str:
    return "Rp" + f"{x:,.0f}".replace(",", ".")

def boundary(from_cls: str, to_cls: str):
    for r, a, b in BOUNDS:
        if a == from_cls and b == to_cls:
            return r
    return None

tab_app, tab_model = st.tabs(["Analyze my spending", "About the model"])

# ----------------------------------------------------------------- Tab 1
with tab_app:
    st.title("💸 Where Did My Money Go?")
    st.caption("Understand your spending behavior with AI.")

    income = st.number_input("Monthly income (Rp)", min_value=0, value=5_000_000, step=100_000, format="%d")
    expenses = st.number_input("Monthly expenses (Rp)", min_value=0, value=3_500_000, step=100_000, format="%d")

    if st.button("Predict my spending behavior", type="primary", use_container_width=True):
        if income <= 0:
            st.error("Monthly income must be greater than 0.")
        else:
            ratio = expenses / income
            proba = predict_proba(ratio)
            pred = max(proba, key=proba.get)

            st.divider()
            st.subheader("Your analysis result")
            st.markdown(
                f"<div style='padding:18px;border-radius:12px;background:{COLORS[pred]}22;"
                f"border:2px solid {COLORS[pred]};text-align:center'>"
                f"<div style='font-size:14px;opacity:.7'>Predicted classification</div>"
                f"<div style='font-size:34px;font-weight:700;color:{COLORS[pred]}'>{pred} Spending</div>"
                f"<div style='font-size:14px;opacity:.7'>Model confidence: {proba[pred]*100:.0f}%</div></div>",
                unsafe_allow_html=True)
            st.write("")
            st.write(MEANING[pred])

            if expenses > income:
                st.warning("Your expenses are larger than your income. The model has never seen "
                           "such a case in its training data, so treat this result as indicative only.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Income", rp(income))
            c2.metric("Expenses", rp(expenses), f"{ratio*100:.0f}% of income", delta_color="off")
            c3.metric("Remaining", rp(income - expenses))

            st.markdown("**Probability for each class**")
            st.bar_chart(pd.DataFrame({"Probability": [proba[c] for c in CLASSES]},
                                      index=[f"{c}" for c in CLASSES]), horizontal=True)

            b1, b2 = boundary("Low", "Moderate"), boundary("Moderate", "High")
            if b1 and b2:
                st.info(
                    f"With an income of {rp(income)}, the model considers spending **below "
                    f"{rp(income*b1)}** as Low, **{rp(income*b1)} to {rp(income*b2)}** as Moderate, "
                    f"and **above {rp(income*b2)}** as High.")

# ----------------------------------------------------------------- Tab 2
with tab_model:
    st.header("About the model")
    st.write(
        f"The classifier is a **{ARTIFACT['model_name']}** trained on a survey in which 68 respondents "
        "labelled 8 income/expense scenarios as Low, Moderate or High Spending (544 labelled examples). "
        "The model's only input is the **expense ratio** (expenses ÷ income)."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Macro-F1 (unseen cases)", f"{ARTIFACT['loco_f1_macro']:.3f}")
    c2.metric("Hold-out accuracy", f"{ARTIFACT['holdout_accuracy']:.3f}")
    c3.metric("Max possible accuracy", f"{ARTIFACT['ceiling_accuracy']:.3f}")
    st.caption("The maximum possible accuracy is limited because respondents did not always agree on the label "
               "of the same scenario.")

    st.image("outputs/probability_curve.png", caption="How the model's probabilities change with the expense ratio")
    st.image("outputs/confusion_matrix.png", caption="Confusion matrix")
    st.image("outputs/model_comparison.png", caption="Comparison of the algorithms")

    st.subheader("Limitations")
    st.markdown(
        "- The labels reflect the **opinions of 68 respondents**, mostly students aged 20 or younger.\n"
        "- Only **8 scenarios** were rated, so no example lies between 25% and 50% or between 50% and 75% "
        "of income. The exact class boundaries are therefore estimates.\n"
        "- The model classifies spending *relative to income*; it is not financial advice."
    )