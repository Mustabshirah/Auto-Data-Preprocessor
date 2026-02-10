import streamlit as st
import pandas as pd
import os
from agent.data_agent import run_agent

st.set_page_config(page_title="AI Data Preprocessor", layout="wide")
st.title("🧠 Autonomous Data Preprocessing Agent")

os.makedirs("data", exist_ok=True)  # Ensure folder exists

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# --- Streamlit progress callback ---
progress_bar = st.progress(0)
progress_text = st.empty()

def update_progress(current, total):
    progress_bar.progress(current / total)
    progress_text.text(f"Processing chunk {current}/{total}")

# --- Cached preprocessing function ---
@st.cache_data(show_spinner=True)
def preprocess_file(file_path):
    # run_agent now handles original types automatically
    return run_agent(file_path, progress_callback=update_progress)

if uploaded_file:
    file_path = os.path.join("data", uploaded_file.name)
    try:
        # Save uploaded CSV safely
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    except PermissionError:
        st.error("Permission denied: Close any open Excel/CSV files and try again.")
        st.stop()

    # Run preprocessing (chunked + progress)
    analysis, suggestions, cleaned_df = preprocess_file(file_path)

    #st.subheader("📊 Dataset Analysis")
    #st.json(analysis)

    st.subheader("🤖 Agent Suggestions")
    st.write(suggestions)

    st.subheader("✅ Cleaned Dataset Preview")
    st.dataframe(cleaned_df.head())

    st.download_button(
        "Download Cleaned CSV",
        cleaned_df.to_csv(index=False),
        file_name="cleaned_data.csv"
    )
