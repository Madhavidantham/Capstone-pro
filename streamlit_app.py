
import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(
    page_title="Eco-Verify | Greenwashing Detector",
    page_icon="🌿",
    layout="wide"
)
@st.cache_resource
def load_model():
    MODEL_DIR = "eco_verify_distilbert_climate"
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    model     = model.to(device)
    model.eval()
    return model, tokenizer, device

model, tokenizer, device = load_model()

def score(text, max_len=128):
    enc = tokenizer(text, max_length=max_len, padding="max_length",
                    truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(
            input_ids      = enc["input_ids"].to(device),
            attention_mask = enc["attention_mask"].to(device)
        ).logits
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    gas   = round(float(probs[0]) * 100, 2)
    if gas >= 80:   verdict, color = "✅ Highly Authentic",     "#2ecc71"
    elif gas >= 60: verdict, color = "🟡 Likely Authentic",     "#f1c40f"
    elif gas >= 40: verdict, color = "🟠 Borderline / Vague",   "#e67e22"
    else:           verdict, color = "🔴 Likely Greenwashing",  "#e74c3c"
    return gas, verdict, color, round(float(probs[0])*100,1), round(float(probs[1])*100,1)

st.title("🌿 Eco-Verify: Corporate Greenwashing Detector")
st.markdown(
    "**AI-powered ESG claim verification using DistilBERT fine-tuned on "
    "[climate_fever_fixed](https://huggingface.co/datasets/rexarski/climate_fever_fixed)**  "
    "| Team ID: 11913 | Mentor: MOHAN"
)
st.divider()

tab1, tab2 = st.tabs(["🔍 Single Claim", "📄 Full ESG Report"])

with tab1:
    st.subheader("Score a Single ESG Claim")
    user_input = st.text_area(
        "Enter an ESG / sustainability claim:",
        placeholder="e.g. Our Scope 1 emissions fell 42%, verified by Bureau Veritas.",
        height=100
    )
    if st.button("Analyse Claim", type="primary"):
        if user_input.strip():
            with st.spinner("Analysing..."):
                gas, verdict, color, p_a, p_g = score(user_input)

            col1, col2, col3 = st.columns(3)
            col1.metric("Green Authenticity Score", f"{gas} / 100")
            col2.metric("P(Authentic)",    f"{p_a}%")
            col3.metric("P(Greenwashing)", f"{p_g}%")

            st.markdown(f"### Verdict: {verdict}")
            st.progress(int(gas))
        else:
            st.warning("Please enter a claim to analyse.")

with tab2:
    st.subheader("Score an Entire ESG Report")
    st.info("Enter one sentence/claim per line.")
    report_input = st.text_area(
        "Paste ESG report sentences (one per line):",
        height=200,
        placeholder="Sentence 1\nSentence 2\nSentence 3"
    )
    if st.button("Analyse Report", type="primary"):
        sentences = [s.strip() for s in report_input.strip().split("\n") if s.strip()]
        if sentences:
            with st.spinner(f"Analysing {len(sentences)} sentences..."):
                rows = []
                for s in sentences:
                    gas, verdict, color, p_a, p_g = score(s)
                    rows.append({"Claim": s[:80]+"..." if len(s)>80 else s,
                                 "GAS": gas, "Verdict": verdict,
                                 "P(Authentic)": p_a, "P(Greenwashing)": p_g})
                df = pd.DataFrame(rows)

            avg_gas = df["GAS"].mean()
            st.metric("Average Report GAS", f"{avg_gas:.1f} / 100")

            if avg_gas >= 80:   rep_v = "✅ HIGHLY AUTHENTIC"
            elif avg_gas >= 60: rep_v = "🟡 LIKELY AUTHENTIC"
            elif avg_gas >= 40: rep_v = "🟠 BORDERLINE — Request More Evidence"
            else:               rep_v = "🔴 HIGH GREENWASHING RISK"
            st.markdown(f"**Report Verdict: {rep_v}**")

            st.dataframe(df, use_container_width=True)

            # Bar chart
            fig, ax = plt.subplots(figsize=(9, max(3, len(df)*0.5)))
            colors = ["#2ecc71" if g>=80 else "#f1c40f" if g>=60
                      else "#e67e22" if g>=40 else "#e74c3c" for g in df["GAS"]]
            ax.barh(df["Claim"], df["GAS"], color=colors)
            ax.axvline(50, color="gray", linestyle="--")
            ax.set_xlabel("Green Authenticity Score")
            ax.set_xlim(0, 105)
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning("Please enter at least one sentence.")

st.divider()
st.caption("Eco-Verify | DistilBERT fine-tuned on rexarski/climate_fever_fixed | Team 11913")
