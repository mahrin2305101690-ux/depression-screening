# app.py — Early Depression Risk Screening (Gen Z)
# Run on your computer:  streamlit run app.py
# Needs depression_model.joblib (made by Step 23) in the same folder.

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Early Depression Risk Screening", page_icon="🧠")


@st.cache_resource
def load_bundle():
    return joblib.load("depression_model.joblib")


bundle = load_bundle()

QUESTIONS = {
    "Q1": "I felt more easily irritated than usual.",
    "Q2": "I felt overwhelmed by everyday problems that I had to deal with.",
    "Q3": "I felt guilty about things I did or did not do.",
    "Q4": "I kept thinking about negative things even when I wanted to focus on something else.",
    "Q5": "I found it harder than usual to remember names, tasks, appointments, or everyday details.",
    "Q6": "I found it difficult to make everyday decisions when I needed to choose what to do.",
    "Q7": "I felt that I was responsible when things went wrong in my life.",
    "Q8": "I chose to spend less time with other people than I normally would.",
    "Q9": "I experienced more aches or pains in my body than usual.",
    "Q10": "I felt that I had less energy than usual.",
    "Q11": "I felt that my ability to study or learn had become lower than usual.",
    "Q12": "I found it harder than usual to communicate or interact with close family members.",
}
DOMAINS = {
    "Emotional": ["Q1", "Q2", "Q3", "Q4"],
    "Cognitive": ["Q5", "Q6", "Q7"],
    "Behavioral": ["Q8"],
    "Physiological": ["Q9", "Q10"],
    "Functional": ["Q11", "Q12"],
}
ANSWERS = list(bundle["answer_scale"].keys())      # Never, Rarely, Sometimes, Often, Almost always


def predict(answers):
    """Same rule as predict_person in Step 23 (early-focus rule)."""
    row = pd.DataFrame([{q: bundle["answer_scale"][answers[q]] for q in bundle["input_columns"]}])
    v = bundle["early_focus_value"]
    if bundle["type"] == "score":
        score = bundle["model"].predict(row)[0]
        cls = int(np.digitize(score, [bundle["cutoffs"][0] - v, bundle["cutoffs"][1] + v]))
        return cls, None
    proba = bundle["model"].predict_proba(row)[0]
    cls = int(np.argmax(proba * np.array([1.0, v, 1.0])))
    return cls, proba


# ---------------- Page ----------------
st.title("🧠 Early Depression Risk Screening")
st.write("Think about the **past week**. For each sentence, choose how often it was true for you.")
st.info("This is a research screening tool, **not a medical diagnosis**.")

with st.form("questions"):
    answers = {}
    for domain, qs in DOMAINS.items():
        st.subheader(domain)
        for q in qs:
            answers[q] = st.radio(f"{q}. {QUESTIONS[q]}", ANSWERS, index=None, horizontal=True, key=q)
    submitted = st.form_submit_button("See my result")

if submitted:
    if any(a is None for a in answers.values()):
        st.warning("Please answer all 12 questions.")
    else:
        cls, proba = predict(answers)
        name = bundle["class_names"][cls]
        if cls == 0:
            st.success(f"Result: **{name}**")
            st.write("Your answers show a low risk at the moment. Keep looking after yourself.")
        elif cls == 1:
            st.warning(f"Result: **{name}**")
            st.write("Your answers show some early signs. Talking to someone you trust, "
                     "or a counsellor, early can really help.")
        else:
            st.error(f"Result: **{name}**")
            st.write("Your answers show a high level of symptoms. Please consider talking to a "
                     "mental-health professional soon.")

        if proba is not None:
            st.write("How sure the model is:")
            st.bar_chart(pd.Series(proba, index=bundle["class_names"]))
            if proba.max() < 0.5:
                st.caption("⚠️ The model is not very sure about this result. A professional check is recommended.")

st.divider()
st.caption(f"Model: {bundle['model_name']} | inputs: 12 questions | decision rule: early-focus "
           f"(v = {bundle['early_focus_value']:g}). Research prototype for a thesis.")
