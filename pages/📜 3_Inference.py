import streamlit as st
import pandas as pd
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Model Inference",
    page_icon="🔮",
    layout="wide"
)

st.title("🔮 Page 3: Model Inference")

# --- Initial Check ---
# Define all keys that the training page is expected to save.
required_keys = [
    'model', 
    'final_feature_names', 
    'original_features', 
    'categorical_cols', 
    'numeric_cols', 
    'target_column', 
    'df_processed'
]

# Check if all required keys exist. The 'all()' ensures every item is True.
if not all(key in st.session_state for key in required_keys):
    st.warning("Required model data not found. Please train a model on the '2_XGBoost_Regression' page first.")
    st.stop()

# --- Load artifacts from session state ---
model = st.session_state['model']
final_feature_names = st.session_state['final_feature_names']
original_features = st.session_state['original_features']
categorical_cols = st.session_state['categorical_cols']
numeric_cols = st.session_state['numeric_cols']
target_column = st.session_state['target_column']
df = st.session_state['df_processed']  # Used to get options for categorical features

# --- Helper function for preprocessing ---
def preprocess_for_prediction(input_df, final_cols, cat_cols):
    """Preprocesses a dataframe to match the model's training format."""
    processed_df = input_df.copy()
    
    # Handle categorical features using one-hot encoding
    if cat_cols:
        processed_df = pd.get_dummies(processed_df, columns=cat_cols, drop_first=True, dtype=float)
    
    # Reindex to match the exact training columns, filling missing ones with 0
    processed_df = processed_df.reindex(columns=final_cols, fill_value=0)
    return processed_df

# --- Prediction Mode Tabs ---
manual_tab, bulk_tab = st.tabs(["👤 Manual Prediction", "📁 Bulk Prediction"])

# --- Manual Prediction Tab ---
with manual_tab:
    st.header("👤 Predict a Single Instance")
    st.markdown("Enter the feature values below to get a prediction.")
    
    input_data = {}
    
    # Create input fields dynamically in 3 columns
    cols = st.columns(3)
    col_idx = 0
    for feature in original_features:
        with cols[col_idx % 3]:
            if feature in numeric_cols:
                # Use mean as a default value for numeric inputs
                default_val = float(df[feature].mean())
                input_data[feature] = st.number_input(f"Enter {feature}", value=default_val)
            elif feature in categorical_cols:
                # Use unique values from the original dataframe as options
                options = [''] + list(df[feature].unique())
                input_data[feature] = st.selectbox(f"Select {feature}", options=options)
        col_idx += 1

    if st.button("✨ Predict", type="primary"):
        # Basic validation for categorical features
        if any(val == '' for key, val in input_data.items() if key in categorical_cols):
            st.error("Please select a value for all categorical features.")
        else:
            input_df = pd.DataFrame([input_data])
            processed_input = preprocess_for_prediction(input_df, final_feature_names, categorical_cols)
            
            # Ensure column order is exactly the same
            processed_input = processed_input[final_feature_names]
            
            prediction = model.predict(processed_input)[0]
            
            st.success(f"**Predicted {target_column}:**")
            st.metric(label="Prediction", value=f"{prediction:,.2f}")

# --- Bulk Prediction Tab ---
with bulk_tab:
    st.header("📁 Predict from a CSV File")
    st.markdown(f"Upload a CSV file with the same features as the training data (the target column **'{target_column}'** is not required).")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            bulk_df = pd.read_csv(uploaded_file)
            st.write("Uploaded Data Preview:")
            st.dataframe(bulk_df.head())
            
            original_bulk_df = bulk_df.copy()
            processed_bulk_df = preprocess_for_prediction(bulk_df, final_feature_names, categorical_cols)
            
            # Ensure column order
            processed_bulk_df = processed_bulk_df[final_feature_names]

            predictions = model.predict(processed_bulk_df)
            original_bulk_df[f'Predicted_{target_column}'] = predictions
            
            st.success("Predictions completed successfully!")
            st.write("Data with Predictions:")
            st.dataframe(original_bulk_df)
            
            csv = original_bulk_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv,
                file_name='predictions.csv',
                mime='text/csv',
            )
            
        except Exception as e:
            st.error(f"An error occurred during bulk prediction: {e}")