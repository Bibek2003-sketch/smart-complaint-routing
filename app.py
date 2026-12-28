import re
import joblib
import streamlit as st

tfidf = joblib.load("tfidf.joblib")
model = joblib.load("model.joblib")

def clean(text):
    text = text.lower()
    text = re.sub(r"x{2,}", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

st.title("Smart Complaint Routing")
complaint = st.text_area("Enter your complaint")

if st.button("Predict") and complaint.strip():
    probs = model.predict_proba(tfidf.transform([clean(complaint)]))[0]
    top3 = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)[:3]

    if top3[0][1] < 0.50:
        st.warning("Low confidence: send this complaint for human review.")
    for name, p in top3:
        st.write(f"**{name}**: {p:.0%}")
