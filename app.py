import streamlit as st
import pandas as pd
import seaborn as sns
from utils import profile_dataframe, sample_dataframe
from orchestrator import get_cleaning_plan
from worker import clean_column_with_llm
from synthesizer import synthesize_cleaned_data

# Set up the Streamlit page configuration
st.set_page_config(page_title="Agentic Data Cleaning (LLM)", layout="centered")

# App title and description
st.title("🧹 Agentic Data Cleaning Pipeline (LLM-powered)")
st.write("Upload a CSV or use the Titanic sample. Enter your ChatGroq API key. The LLM will plan and execute cleaning steps for you!")

# --- Sidebar: API key and dataset selection ---
st.sidebar.header("Setup")
# User enters their ChatGroq API key (required for LLM calls)
groq_api_key = st.sidebar.text_input("Enter your ChatGroq API key", type="password")

# User chooses between the Titanic sample or uploading their own CSV
sample_choice = st.sidebar.radio("Choose data source:", ["Titanic sample (recommended)", "Upload CSV"], index=0)

# Load the selected dataset
if sample_choice == "Titanic sample (recommended)":
    df = sns.load_dataset('titanic')
    st.info("Using Titanic sample dataset (from seaborn)")
    file_name = "titanic_sample.csv"
else:
    uploaded = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        file_name = uploaded.name
    else:
        df = None
        file_name = None

# --- Main: Data preview and profiling ---
if df is not None:
    # Show the first 10 rows as a preview
    st.subheader("Data Preview (first 10 rows)")
    st.dataframe(df.head(10))

    # Use the first 50 rows for LLM processing and cleaning analysis
    df_sample = sample_dataframe(df, n=50)
    st.write(f"\nUsing the first {len(df_sample)} rows for fast LLM processing and analysis.")

    # Profile the data for the LLM orchestrator
    profile = profile_dataframe(df_sample)
    st.subheader("Data Profile (for LLM)")
    st.json(profile)

    # --- Run agentic cleaning pipeline ---
    if groq_api_key and st.button("Clean Data with LLM"):
        with st.spinner("Orchestrator LLM is planning cleaning steps..."):
            plan = get_cleaning_plan(profile, df_sample, groq_api_key)
        if not plan:
            st.error("LLM did not return a valid cleaning plan. Please try again or check your API key.")
        else:
            st.subheader("LLM Cleaning Plan")
            st.json(plan)

            cleaned_columns = {}
            st.subheader("Cleaning Progress (with LLM-generated code and validation)")
            progress = st.progress(0)
            # For each cleaning task, run the worker and show before/after/code/errors
            for i, task in enumerate(plan):
                col = task['column']
                st.markdown(f"### Cleaning column: `{col}` — {task['operation']}")
                st.write(f"**Details:** {task.get('details','')}")
                cleaned_col, code, error, before_vals, after_vals = clean_column_with_llm(task, df_sample[col], groq_api_key)
                cleaned_columns[col] = cleaned_col
                st.markdown("**LLM-generated code:**")
                st.code(code, language='python')
                st.markdown("**Before (first 10 values):**")
                st.write(before_vals)
                st.markdown("**After (first 10 values):**")
                st.write(after_vals)
                if error:
                    st.error(error)
                else:
                    st.success("Cleaning applied successfully.")
                progress.progress((i+1)/len(plan))
            progress.empty()

            # Synthesize cleaned data from all cleaned columns
            cleaned_df = synthesize_cleaned_data(df_sample, cleaned_columns)
            st.subheader("Cleaned Data Preview (first 10 rows)")
            st.dataframe(cleaned_df.head(10))

            # Download button for the cleaned data
            csv = cleaned_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Cleaned Data as CSV",
                data=csv,
                file_name=f"cleaned_{file_name or 'data'}.csv",
                mime="text/csv"
            )
else:
    st.info("Please upload a CSV or use the Titanic sample to get started.") 