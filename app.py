import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import streamlit as st
import pandas as pd
import plotly.express as px
from transformers import pipeline
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon="🧠",
    layout="wide"
)

# ─── Load Model (cached so it only loads once) ───────────────────────────────
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        top_k=None,   # returns scores for ALL labels
	local_files_only=True
    )

# ─── Helper: run model + clean output ────────────────────────────────────────
def analyse(text: str, classifier) -> dict:
    """Returns dict with label, confidence, and all scores."""
    results = classifier(text[:512])[0]          # model max is 512 tokens
    results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    top = results_sorted[0]
    label = top["label"].capitalize()
    confidence = round(top["score"] * 100, 2)
    all_scores = {r["label"].capitalize(): round(r["score"] * 100, 2) for r in results_sorted}
    return {"label": label, "confidence": confidence, "scores": all_scores}

# ─── Label → colour mapping ───────────────────────────────────────────────────
COLOURS = {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#f39c12"}

def badge(label: str) -> str:
    colour = COLOURS.get(label, "#888")
    return f'<span style="background:{colour};color:white;padding:4px 14px;border-radius:20px;font-weight:600">{label}</span>'

# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════
st.title("🧠 Sentiment Analysis App")
st.caption("Powered by RoBERTa · Cardiff NLP")

classifier = load_model()

tab1, tab2 = st.tabs(["📝 Single Text", "📂 Batch CSV Upload"])

# ─── Tab 1: Single Text ───────────────────────────────────────────────────────
with tab1:
    st.subheader("Analyse a single sentence or review")
    user_input = st.text_area("Enter text here", height=150,
                              placeholder="e.g. The product was absolutely fantastic!")
    
    if st.button("Analyse", type="primary", use_container_width=True):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Running model..."):
                result = analyse(user_input, classifier)

            st.markdown("---")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("**Prediction**")
                st.markdown(badge(result["label"]), unsafe_allow_html=True)
                st.metric("Confidence", f"{result['confidence']}%")

            with col2:
                st.markdown("**Score breakdown**")
                scores_df = pd.DataFrame(
                    result["scores"].items(), columns=["Sentiment", "Score (%)"]
                ).sort_values("Score (%)", ascending=True)
                fig = px.bar(
                    scores_df, x="Score (%)", y="Sentiment", orientation="h",
                    color="Sentiment",
                    color_discrete_map=COLOURS,
                    range_x=[0, 100],
                    text_auto=".1f"
                )
                fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                                  height=200)
                st.plotly_chart(fig, use_container_width=True)

# ─── Tab 2: CSV Batch Upload ──────────────────────────────────────────────────
with tab2:
    st.subheader("Upload a CSV and analyse all rows")

    st.info("📌 Your CSV must have a column named **`text`** containing the sentences to analyse.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("❌ No column named `text` found. Please rename your text column to `text`.")
        else:
            st.success(f"✅ Loaded **{len(df)} rows**. Preview:")
            st.dataframe(df.head(5), use_container_width=True)

            if st.button("Run Batch Analysis", type="primary", use_container_width=True):
                labels, confidences = [], []
                progress = st.progress(0, text="Analysing…")
                total = len(df)

                for i, text in enumerate(df["text"].astype(str)):
                    res = analyse(text, classifier)
                    labels.append(res["label"])
                    confidences.append(res["confidence"])
                    progress.progress((i + 1) / total, text=f"Analysing row {i+1} of {total}…")

                progress.empty()
                df["Sentiment"] = labels
                df["Confidence (%)"] = confidences

                st.markdown("---")
                st.subheader("📊 Results")

                # Metrics row
                counts = df["Sentiment"].value_counts()
                cols = st.columns(len(counts))
                for col, (label, count) in zip(cols, counts.items()):
                    col.metric(label, count, f"{round(count/total*100,1)}%")

                # Charts side by side
                c1, c2 = st.columns(2)
                with c1:
                    fig_pie = px.pie(
                        values=counts.values, names=counts.index,
                        color=counts.index, color_discrete_map=COLOURS,
                        title="Sentiment Distribution"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                with c2:
                    fig_bar = px.bar(
                        x=counts.index, y=counts.values,
                        color=counts.index, color_discrete_map=COLOURS,
                        labels={"x": "Sentiment", "y": "Count"},
                        title="Sentiment Count",
                        text_auto=True
                    )
                    fig_bar.update_layout(showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)

                # Full results table
                st.markdown("**Full Results Table**")
                st.dataframe(df, use_container_width=True)

                # Download button
                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Results as CSV",
                    data=csv_out,
                    file_name="sentiment_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
