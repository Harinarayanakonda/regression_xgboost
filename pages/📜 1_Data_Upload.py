import streamlit as st
import pandas as pd
import os
from sklearn.datasets import fetch_california_housing

# Set page configuration
st.set_page_config(
    page_title="Data Upload and Preprocessing",
    page_icon="📤",
    layout="wide"
)

# --- Helper Functions ---
def load_data(uploaded_file):
    """Loads data from an uploaded file into a pandas DataFrame."""
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            return pd.read_json(uploaded_file)
        elif uploaded_file.name.endswith('.txt'):
            return pd.read_csv(uploaded_file, sep='\t')
        else:
            st.error("Unsupported file format. Please upload a CSV, Excel, JSON, or TXT file.")
            return None
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

# --- Page Content ---
st.title("📤 Page 1: Data Upload & Preprocessing")
st.markdown("""
Welcome! This first step is all about getting your data ready for training.

**Instructions:**
1.  **Upload your dataset** using the file uploader below or load the sample dataset.
2.  **Preview the data** to ensure it's loaded correctly.
3.  **Remove any unwanted columns** before proceeding to model training.
""")

# --- 1. File Upload ---
st.header("1. Upload Your Dataset")
uploaded_file = st.file_uploader(
    "Choose a file (CSV, Excel, JSON, TXT)",
    type=['csv', 'xls', 'xlsx', 'json', 'txt'],
    help="Upload your dataset in one of the supported formats."
)

if uploaded_file is not None:
    df = load_data(uploaded_file)
    if df is not None:
        st.session_state['df_original'] = df
        st.session_state['df_processed'] = df.copy()
        st.success(f"Successfully loaded `{uploaded_file.name}` with {df.shape[0]} rows and {df.shape[1]} columns.")
else:
    if st.button("Load Sample Dataset (California Housing)"):
        sample_path = "sample_data.csv"
        if not os.path.exists(sample_path):
            housing = fetch_california_housing(as_frame=True)
            sample_df = housing.frame
            sample_df.to_csv(sample_path, index=False)
        
        st.session_state['df_original'] = pd.read_csv(sample_path)
        st.session_state['df_processed'] = st.session_state['df_original'].copy()
        st.success("Loaded the California Housing sample dataset.")

# --- 2. Data Preview and Column Elimination ---
if 'df_processed' in st.session_state:
    df_processed = st.session_state['df_processed']

    st.header("2. Preview and Preprocess Data")
    st.subheader("Dataset Preview (First 5 Rows)")
    st.dataframe(df_processed.head())

    st.subheader("Column Elimination")
    st.markdown("Select columns you want to **remove** from the dataset.")

    all_columns = df_processed.columns.tolist()
    columns_to_drop = st.multiselect(
        "Select columns to drop:",
        options=all_columns,
        help="Choose one or more columns that are not needed for the model."
    )

    if columns_to_drop:
        df_after_drop = df_processed.drop(columns=columns_to_drop)
        st.session_state['df_processed'] = df_after_drop
        st.success(f"Columns `{', '.join(columns_to_drop)}` have been removed.")
        st.subheader("Preview After Column Removal")
        st.dataframe(st.session_state['df_processed'].head())
    else:
        st.session_state['df_processed'] = st.session_state.get('df_original', pd.DataFrame()).copy()

    st.subheader("Final Dataset for Training")
    final_df = st.session_state['df_processed']
    st.info(f"The dataset for training has **{final_df.shape[0]} rows** and **{final_df.shape[1]} columns**.")
    st.dataframe(final_df.head())

    st.markdown("---")
    st.success("Preprocessing complete! You can now proceed to the **2_XGBoost_Regression** page.")